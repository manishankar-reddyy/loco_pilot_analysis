# Loco Pilot – Client-side Upload Agent

Watches a folder on the client's server and uploads every finished video to S3 automatically.
It only **reads** the folder. It never changes, moves or deletes the client's files.

## What the agent does

1. Scans the folder every `scan_interval_seconds` (default 30 s), including sub-folders.
2. Waits until a file is complete: size and modified time unchanged for `stable_seconds`
   (default 120 s) and the file can be opened (so files still being copied are skipped).
3. Uploads it to `s3://<bucket>/<prefix>/<client_id>/<sub-folder path>/<file>` using multipart upload.
   S3 shows the object only when the whole upload has finished, so Tride's trigger fires once per
   complete file.
4. Records the file in a local SQLite file (`uploader_state.db`), so it is never uploaded twice,
   including after a restart. If a file is edited later (new size or time), it is uploaded again.
5. Retries failures with back-off (30 s, 60 s, … up to 15 min), and resumes after network loss,
   reboot or power cut.

Integrity: S3 verifies a SHA-256 checksum of every upload (upload fails on mismatch), and the
file's SHA-256 is stored as object metadata `sha256`.

## What you need from Tride

| Item | Example |
|---|---|
| Bucket name and region | `tride-loco-landing`, `ap-south-1` |
| Client ID (S3 folder name) | `client-demo` |
| AWS access (profile or key pair) with upload-only rights | see "Tride setup" below |

And from the client: the **full path of the video folder** and a user account on the machine that
can **read** it.

## Install (on the client machine; Python 3.8+)

```bash
pip install -r requirements.txt
cp config.example.ini config.ini      # Windows: copy config.example.ini config.ini
```

Edit `config.ini`. At minimum set: `[source] folder`, `[s3] bucket / region / client_id`, and the
credentials (`[auth]`, or the environment variables `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

## Run

```bash
python uploader.py --config config.ini --check      # 1. test folder access + S3 access
python uploader.py --config config.ini --dry-run    # 2. list what would be uploaded
python uploader.py --config config.ini              # 3. run continuously
```

`--once` uploads everything that is ready and exits (useful for a scheduled task).

`--check` writes a small file to `<prefix>/<client_id>/_agent_check/<hostname>.txt`. It does not
have a video extension, so it does not trigger analysis.

## Run it automatically at boot

**Linux (systemd)** – `/etc/systemd/system/loco-uploader.service`:

```ini
[Unit]
Description=Loco Pilot upload agent
After=network-online.target

[Service]
User=lococlient
WorkingDirectory=/opt/loco-uploader
ExecStart=/usr/bin/python3 /opt/loco-uploader/uploader.py --config /opt/loco-uploader/config.ini
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now loco-uploader
journalctl -u loco-uploader -f
```

**Windows** – use Task Scheduler: trigger "At startup", action
`python.exe C:\loco-uploader\uploader.py --config C:\loco-uploader\config.ini`, run whether the user
is logged on or not, restart on failure. (Or wrap it as a service with NSSM.)

If the folder is a network share, run the task as a user who has access to that share. Mapped
drive letters are not available to services, so use the full `\\server\share\...` path.

## Tride setup (S3 side, one time)

1. Create a private bucket (block all public access, default encryption on).
2. Create an IAM user/role for each client with **upload-only** rights on that client's prefix:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject", "s3:AbortMultipartUpload"],
    "Resource": "arn:aws:s3:::tride-loco-landing/incoming/client-demo/*"
  }]
}
```

   (If you use `aws:kms` encryption also allow `kms:GenerateDataKey` on that key.)
3. Add an S3 event notification (ObjectCreated, prefix `incoming/`, suffixes `.mp4`, `.avi`,
   `.mkv`, `.mov`) to the SQS queue that feeds the analysis workers.
4. Add a lifecycle rule on `incoming/` to abort incomplete multipart uploads after 3 days, and to
   expire objects after the retention you agreed (backstop; the analysis worker deletes the video
   after the report is ready).

## Settings (config.ini)

| Setting | Meaning |
|---|---|
| `[source] folder` | Folder to watch (full path) |
| `extensions` | File types to upload |
| `stable_seconds` | How long a file must be unchanged before upload |
| `[s3] client_id` | Name of this client's folder in S3 |
| `[upload] max_bandwidth_mbps` | Upload speed limit (0 = unlimited) |
| `compute_sha256` | Store the SHA-256 in the object metadata |

## Notes and limits

- The agent does not delete anything on the client side. If the client wants space freed after
  upload, that must be their own policy (the log shows what was uploaded).
- Only one agent can run per config file (a lock file prevents duplicates).
- A file that stays open and locked by the recorder (Windows) is skipped until it is released.
- Files already in the folder when the agent first starts are uploaded too. To skip old files, move
  them out of the folder first, or ask Tride for a "start date" option.
- Keep the clock on the machine correct (the log and metadata use local time).
