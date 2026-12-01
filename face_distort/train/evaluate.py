#!/usr/bin/env python3
"""Evaluate a checkpoint on the test (or val) split of a face_distort dataset.

  python train/evaluate.py --ckpt runs/exp1/best.pt --data dataset/ --split test
"""
import argparse
import json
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
from train.device import get_device
from train.flip_map import HEATMAP_IDX
from train.infer import load_run
from train.losses import try_identity, try_lpips
from train.metrics import compute_metrics
from train.viz import make_grid, to_uint8_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None,
                    help="DataLoader workers (default 0 on Windows, 2 elsewhere)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None, help="optional folder for a pred grid PNG + metrics.json")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    args = ap.parse_args()

    device = get_device(args.device)
    model, cfg = load_run(args.ckpt, device)
    size = int(cfg["data"]["size"])
    dkw = dict(size=size, use_flow=True, use_landmarks=True,
               use_heatmaps=bool(cfg["model"].get("landmark_cond")),
               flip_p=0.0, color_jitter=0.0,
               include_identity=bool(cfg["data"].get("include_identity", True)),
               heatmap_sigma=float(cfg["data"].get("heatmap_sigma", 3.0)),
               gender=args.gender)
    loader = make_loader(args.data, args.split, batch=args.batch, workers=args.workers,
                         shuffle=False, **dkw)
    lpips_net = try_lpips(device)
    id_net = try_identity(device)
    acc, n = {}, 0
    grid = None
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(batch["x"], heatmaps=batch.get("heatmaps"))
            mets = compute_metrics(out, batch, lpips_net, id_net)
            for k, v in mets.items():
                acc[k] = acc.get(k, 0.0) + v
            n += 1
            if grid is None:
                grid = make_grid(batch, out, max_n=8)
            if args.max_batches and n >= args.max_batches:
                break
    mets = {k: v / max(n, 1) for k, v in acc.items()}
    print(" ".join(f"{k}={v:.4f}" for k, v in mets.items()) + f"  (n_batches={n})")
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        json.dump(mets, open(out / "metrics.json", "w", encoding="utf-8"), indent=2)
        if grid is not None:
            import cv2
            arr = to_uint8_rgb(grid)
            cv2.imwrite(str(out / "eval_grid.png"), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
