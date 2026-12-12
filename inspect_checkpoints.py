"""Tells you what is inside your .pth files.   Usage:  python inspect_checkpoints.py path\\to\\folder_or_file [more ...]"""
import glob
import os
import sys

import torch

GUESS = [("block1.conv1", "XceptionNet (image model)"), ("conv_stem", "EfficientNet (timm)"),
         ("layer1.0.conv1", "ResNet"), ("features.0.conv", "LCNN_LFCC (audio)"),
         ("fc.weight", "has an fc layer")]


def files(args):
    for a in args:
        if os.path.isdir(a):
            yield from glob.glob(os.path.join(a, "**", "*.pt*"), recursive=True)
        else:
            yield a


for path in files(sys.argv[1:] or ["models"]):
    print("=" * 70)
    print(path, f"({os.path.getsize(path) / 1e6:.1f} MB)")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print("  cannot load:", str(e)[:200]); continue
    if isinstance(ck, torch.nn.Module):
        print("  whole pickled model:", type(ck).__name__); continue
    if isinstance(ck, dict):
        print("  top-level keys:", list(ck.keys())[:12])
        for k in ("best_threshold", "threshold", "epoch", "best_val_auc", "classes", "class_to_idx"):
            if k in ck: print(f"  {k}:", ck[k])
        sd = next((ck[k] for k in ("model_state_dict", "state_dict", "model") if isinstance(ck.get(k), dict)), ck)
    else:
        sd = ck
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if hasattr(v, "shape")}
    print(f"  tensors: {len(sd)}  params: {sum(v.numel() for v in sd.values()) / 1e6:.2f} M")
    for k, v in list(sd.items())[:4]: print("   ", k, tuple(v.shape))
    print("    ...")
    for k, v in list(sd.items())[-3:]: print("   ", k, tuple(v.shape))
    keys = " ".join(sd.keys())
    print("  looks like:", ", ".join(n for p, n in GUESS if p in keys) or "unknown")
