#!/usr/bin/env python3
"""
Loco Pilot client-side upload agent.

Watches a folder on the client's server and uploads every finished video file to S3,
automatically, as soon as it is dumped into the folder.

 * Read-only on the source folder: it never modifies, moves or deletes the client's files.
 * Uploads a file only when it is complete (size and modified time unchanged for
   `stable_seconds`, and the file can be opened for reading).
 * Remembers what it has uploaded (local SQLite file), so restarts never re-upload.
 * Retries failed uploads with back-off; resumes after network or power loss.
 * Integrity: S3 verifies a SHA-256 checksum on upload, and the local SHA-256 is stored
   as object metadata.

Usage:
    python uploader.py --config config.ini --check     # test config + S3 access
    python uploader.py --config config.ini --dry-run   # show what would be uploaded
    python uploader.py --config config.ini             # run continuously
    python uploader.py --config config.ini --once      # upload what is there, then exit
"""
import argparse
import configparser
import fnmatch
import hashlib
import logging
import logging.handlers
import os
import signal
import socket
import sqlite3
import sys
import time
from pathlib import Path

VERSION = '1.0.0'
log = logging.getLogger('loco-uploader')


# ───────────────────────────── configuration ─────────────────────────────

def _list(value):
    return [v.strip() for v in value.split(',') if v.strip()]


def load_config(path):
    cp = configparser.ConfigParser(inline_comment_prefixes=None, interpolation=None)
    if not cp.read(path, encoding='utf-8'):
        sys.exit(f'Config file not found or empty: {path}')

    def get(sec, key, default=None, required=False):
        if cp.has_option(sec, key) and cp.get(sec, key).strip() != '':
            return cp.get(sec, key).strip()
        if required:
            sys.exit(f'Missing required setting [{sec}] {key} in {path}')
        return default

    cfg = {
        'folder': get('source', 'folder', required=True),
        'extensions': [e.lower() if e.startswith('.') else '.' + e.lower()
                       for e in _list(get('source', 'extensions', '.mp4,.avi,.mkv,.mov'))],
        'exclude': _list(get('source', 'exclude_patterns', '*.tmp,*.part,*.partial,*.crdownload,~*,.*')),
        'recursive': get('source', 'recursive', 'true').lower() in ('1', 'true', 'yes'),
        'stable_seconds': int(get('source', 'stable_seconds', '120')),
        'scan_interval': int(get('source', 'scan_interval_seconds', '30')),

        'bucket': get('s3', 'bucket', required=True),
        'region': get('s3', 'region'),
        'prefix': get('s3', 'prefix', 'incoming').strip('/'),
        'client_id': get('s3', 'client_id', required=True).strip('/'),
        'endpoint_url': get('s3', 'endpoint_url'),
        'storage_class': get('s3', 'storage_class', 'STANDARD'),
        'sse': get('s3', 'server_side_encryption', 'AES256'),
        'kms_key_id': get('s3', 'kms_key_id'),

        'profile': get('auth', 'aws_profile'),
        'access_key': get('auth', 'aws_access_key_id'),
        'secret_key': get('auth', 'aws_secret_access_key'),

        'concurrency': int(get('upload', 'max_concurrency', '4')),
        'chunk_mb': int(get('upload', 'multipart_chunk_mb', '64')),
        'bandwidth_mbps': float(get('upload', 'max_bandwidth_mbps', '0')),
        'checksum': get('upload', 'checksum_algorithm', 'SHA256'),
        'local_sha256': get('upload', 'compute_sha256', 'true').lower() in ('1', 'true', 'yes'),

        'state_db': get('agent', 'state_db', 'uploader_state.db'),
        'log_file': get('agent', 'log_file', 'uploader.log'),
        'lock_file': get('agent', 'lock_file', 'uploader.lock'),
        'log_level': get('agent', 'log_level', 'INFO').upper(),
    }
    # state/log files live next to the config unless an absolute path is given
    base = Path(path).resolve().parent
    for k in ('state_db', 'log_file', 'lock_file'):
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else base / p)
    return cfg


def setup_logging(cfg):
    log.setLevel(getattr(logging, cfg['log_level'], logging.INFO))
    fmt = logging.Formatter('%(asctime)s %(levelname)-7s %(message)s')
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    log.addHandler(console)
    try:
        fh = logging.handlers.RotatingFileHandler(cfg['log_file'], maxBytes=10_000_000,
                                                  backupCount=5, encoding='utf-8')
        fh.setFormatter(fmt)
        log.addHandler(fh)
    except OSError as e:
        log.warning('Cannot write log file %s (%s); logging to console only', cfg['log_file'], e)


# ───────────────────────────── helpers ─────────────────────────────

def acquire_lock(path):
    """Allow only one agent instance per config."""
    f = open(path, 'a+')
    try:
        if os.name == 'nt':
            import msvcrt
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                f.write(' ')
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def sha256_of(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def can_open(path):
    try:
        with open(path, 'rb') as f:
            f.read(1)
        return True
    except OSError:
        return False


class State:
    """Local record of uploaded files (keyed by path + size + modified time)."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('''CREATE TABLE IF NOT EXISTS uploaded (
            path TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
            sha256 TEXT, s3_key TEXT, uploaded_at TEXT,
            PRIMARY KEY (path, size, mtime_ns))''')
        self.db.commit()

    def done(self, path, size, mtime_ns):
        r = self.db.execute('SELECT 1 FROM uploaded WHERE path=? AND size=? AND mtime_ns=?',
                            (path, size, mtime_ns)).fetchone()
        return r is not None

    def mark(self, path, size, mtime_ns, sha, key):
        self.db.execute('INSERT OR REPLACE INTO uploaded VALUES (?,?,?,?,?,?)',
                        (path, size, mtime_ns, sha, key, time.strftime('%Y-%m-%d %H:%M:%S')))
        self.db.commit()


# ───────────────────────────── the agent ─────────────────────────────

class Agent:
    def __init__(self, cfg, dry_run=False):
        self.cfg = cfg
        self.dry_run = dry_run
        self.root = Path(cfg['folder'])
        self.state = State(cfg['state_db'])
        self.seen = {}       # path -> {'sig': (size, mtime_ns), 'since': t, 'attempts': n, 'next': t}
        self.stop = False
        self.s3 = None
        self.transfer_cfg = None

    # ---- S3 ----
    def connect(self):
        import boto3
        from boto3.s3.transfer import TransferConfig
        c = self.cfg
        session = boto3.Session(
            profile_name=c['profile'] or None,
            aws_access_key_id=c['access_key'] or None,
            aws_secret_access_key=c['secret_key'] or None,
            region_name=c['region'] or None)
        self.s3 = session.client('s3', endpoint_url=c['endpoint_url'] or None)
        mb = 1024 * 1024
        kwargs = dict(multipart_threshold=c['chunk_mb'] * mb, multipart_chunksize=c['chunk_mb'] * mb,
                      max_concurrency=c['concurrency'], use_threads=True)
        if c['bandwidth_mbps'] > 0:
            kwargs['max_bandwidth'] = int(c['bandwidth_mbps'] * 1_000_000 / 8)
        self.transfer_cfg = TransferConfig(**kwargs)

    def extra_args(self, sha=None, mtime_ns=None):
        c = self.cfg
        extra = {'StorageClass': c['storage_class']}
        if c['sse']:
            extra['ServerSideEncryption'] = c['sse']
            if c['sse'] == 'aws:kms' and c['kms_key_id']:
                extra['SSEKMSKeyId'] = c['kms_key_id']
        if c['checksum']:
            extra['ChecksumAlgorithm'] = c['checksum']
        meta = {'agent-version': VERSION, 'agent-host': socket.gethostname().encode('ascii', 'ignore').decode()}
        if sha:
            meta['sha256'] = sha
        if mtime_ns:
            meta['source-mtime'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(mtime_ns / 1e9))
        extra['Metadata'] = meta
        return extra

    def key_for(self, path):
        rel = Path(path).relative_to(self.root).as_posix()
        return f"{self.cfg['prefix']}/{self.cfg['client_id']}/{rel}"

    # ---- scanning ----
    def candidates(self):
        c = self.cfg

        def wanted(name):
            if Path(name).suffix.lower() not in c['extensions']:
                return False
            return not any(fnmatch.fnmatch(name, pat) for pat in c['exclude'])

        def onerror(e):
            log.error('Cannot read folder: %s', e)

        if c['recursive']:
            for dirpath, dirs, files in os.walk(self.root, onerror=onerror):
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                for name in files:
                    if wanted(name):
                        yield os.path.join(dirpath, name)
        else:
            try:
                for name in os.listdir(self.root):
                    p = os.path.join(self.root, name)
                    if os.path.isfile(p) and wanted(name):
                        yield p
            except OSError as e:
                onerror(e)

    def scan(self):
        """One pass. Returns number of files still waiting (not yet stable / retrying)."""
        now = time.time()
        pending = 0
        live = set()
        for path in self.candidates():
            if self.stop:
                break
            try:
                st = os.stat(path)
            except OSError:
                continue
            sig = (st.st_size, st.st_mtime_ns)
            if st.st_size == 0 or self.state.done(path, *sig):
                continue
            live.add(path)
            rec = self.seen.get(path)
            if rec is None or rec['sig'] != sig:
                self.seen[path] = {'sig': sig, 'since': now, 'attempts': 0, 'next': 0}
                log.info('Detected: %s (%.1f MB)', path, st.st_size / 1e6)
                pending += 1
                continue
            if now - rec['since'] < self.cfg['stable_seconds'] or not can_open(path):
                pending += 1
                continue
            if now < rec['next']:
                pending += 1
                continue
            if not self.upload(path, sig, rec):
                pending += 1
        for p in list(self.seen):
            if p not in live:
                del self.seen[p]
        return pending

    # ---- upload ----
    def upload(self, path, sig, rec):
        size, mtime_ns = sig
        key = self.key_for(path)
        if self.dry_run:
            log.info('[DRY-RUN] would upload %s -> s3://%s/%s', path, self.cfg['bucket'], key)
            rec['next'] = float('inf')
            return True
        try:
            t0 = time.time()
            sha = sha256_of(path) if self.cfg['local_sha256'] else None
            log.info('Uploading %s -> s3://%s/%s', path, self.cfg['bucket'], key)
            self.s3.upload_file(path, self.cfg['bucket'], key, ExtraArgs=self.extra_args(sha, mtime_ns),
                                Config=self.transfer_cfg)
            st = os.stat(path)
            if (st.st_size, st.st_mtime_ns) != sig:
                log.warning('File changed during upload, will upload again: %s', path)
                self.seen[path] = {'sig': (st.st_size, st.st_mtime_ns), 'since': time.time(),
                                   'attempts': 0, 'next': 0}
                return False
            self.state.mark(path, size, mtime_ns, sha, key)
            dt = max(time.time() - t0, 0.001)
            log.info('Uploaded OK: %s (%.1f MB in %.0fs, %.1f MB/s)', key, size / 1e6, dt, size / 1e6 / dt)
            return True
        except Exception as e:  # network, credentials, permissions, ...
            rec['attempts'] += 1
            delay = min(30 * 2 ** (rec['attempts'] - 1), 900)
            rec['next'] = time.time() + delay
            log.error('Upload failed (attempt %d, retry in %ds): %s: %s', rec['attempts'], delay,
                      path, e)
            return False

    # ---- main loop ----
    def run(self, once=False):
        if not self.dry_run:
            self.connect()
        log.info('Agent %s started. Watching %s (stable=%ss, interval=%ss)%s', VERSION, self.root,
                 self.cfg['stable_seconds'], self.cfg['scan_interval'], ' [DRY-RUN]' if self.dry_run else '')
        while not self.stop:
            if not self.root.exists():
                log.error('Source folder not available: %s', self.root)
                pending = 1
            else:
                pending = self.scan()
            if once and pending == 0:
                break
            for _ in range(self.cfg['scan_interval']):
                if self.stop:
                    break
                time.sleep(1)
        log.info('Agent stopped.')

    def check(self):
        """Verify folder access and S3 write access (uploads a tiny test file)."""
        ok = True
        if self.root.is_dir() and os.access(self.root, os.R_OK):
            n = sum(1 for _ in self.candidates())
            log.info('OK  source folder readable: %s (%d matching file(s))', self.root, n)
        else:
            log.error('FAIL source folder not readable: %s', self.root)
            ok = False
        try:
            self.connect()
            key = f"{self.cfg['prefix']}/{self.cfg['client_id']}/_agent_check/{socket.gethostname()}.txt"
            self.s3.put_object(Bucket=self.cfg['bucket'], Key=key,
                               Body=f'agent {VERSION} check {time.ctime()}'.encode(),
                               **{k: v for k, v in self.extra_args().items()
                                  if k in ('ServerSideEncryption', 'SSEKMSKeyId')})
            log.info('OK  S3 write works: s3://%s/%s', self.cfg['bucket'], key)
        except Exception as e:
            log.error('FAIL S3 write: %s', e)
            ok = False
        return ok


def main():
    ap = argparse.ArgumentParser(description='Loco Pilot client-side S3 upload agent')
    ap.add_argument('--config', default='config.ini')
    ap.add_argument('--check', action='store_true', help='test folder + S3 access and exit')
    ap.add_argument('--dry-run', action='store_true', help='log what would be uploaded, upload nothing')
    ap.add_argument('--once', action='store_true', help='upload everything that is ready, then exit')
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg)
    lock = acquire_lock(cfg['lock_file'])
    if lock is None:
        sys.exit('Another instance of the agent is already running for this config.')

    agent = Agent(cfg, dry_run=args.dry_run)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda *_: setattr(agent, 'stop', True))
        except (ValueError, OSError):
            pass
    if args.check:
        sys.exit(0 if agent.check() else 1)
    agent.run(once=args.once)


if __name__ == '__main__':
    main()
