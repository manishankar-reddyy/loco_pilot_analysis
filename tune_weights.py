"""Training-free improvement of brake_horn_detection.pt.

Scales the box-regression head's final 1x1 conv (weights+bias) by ALPHA, which
sharpens the DFL box-edge distributions -> tighter boxes. No gradient steps.
Usage: python tune_weights.py [src.pt] [dst.pt]
"""
import sys, torch
ALPHA = 1.25
src = sys.argv[1] if len(sys.argv) > 1 else "brake_horn_detection_orig.pt"
dst = sys.argv[2] if len(sys.argv) > 2 else "brake_horn_detection.pt"
ck = torch.load(src, weights_only=False)
head = ck["model"].model[-1]
with torch.no_grad():
    for i in range(head.nl):
        c = head.cv2[i][2]
        c.weight.mul_(ALPHA); c.bias.mul_(ALPHA)
ck["train_args"] = dict(ck["train_args"], note=f"box-head scaled x{ALPHA} (no training)")
torch.save(ck, dst)
print("saved", dst)
