#!/usr/bin/env python3
"""Verify that the saved generator flow satisfies y ≈ warp(x, d) under our grid_sample.

  python train/check_convention.py --data dataset_nodegrade/
Prints PSNR of warp(x, gt_flow) vs y. With --no-degrade --no-gt-resample this
should be very high (~40 dB+). With degrade/jitter it will be lower, which is
expected (x is a degraded version of the geometrically warped image).
"""
import argparse
import sys
from pathlib import Path

# Make `python train/train.py` resolve the `train` PACKAGE, not this file.
# Running a script puts its directory first on sys.path, which shadows the package
# (especially if PYTHONPATH already contains the project root).
_ROOT = Path(__file__).resolve().parents[1]
_HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p).resolve() != _HERE]
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))

import torch

from train.dataset import make_loader
from train.metrics import psnr, ssim
from train.warp import warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--padding", default="border")
    args = ap.parse_args()
    loader = make_loader(args.data, "all", size=args.size, batch=8, workers=0, shuffle=False,
                         use_flow=True, use_landmarks=True, flip_p=0.0, color_jitter=0.0)
    ps, ss, n_used = [], [], 0
    for batch in loader:
        has = batch["has_flow"]
        if not has.any():
            continue
        x, y, f = batch["x"][has], batch["y"][has], batch["flow"][has]
        rec = warp(x, f, padding_mode=args.padding)
        ps.append(psnr(rec, y).item())
        ss.append(ssim(rec, y).item())
        n_used += int(has.sum())
        if n_used >= args.n:
            break
    if not ps:
        raise SystemExit("no samples with a saved flow field")
    print(f"warp(x, gt_flow) vs y   PSNR {sum(ps)/len(ps):.2f} dB   SSIM {sum(ss)/len(ss):.4f}   (n={n_used}, size={args.size})")


if __name__ == "__main__":
    main()
