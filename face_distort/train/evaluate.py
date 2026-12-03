#!/usr/bin/env python3
"""Evaluate a checkpoint on the test (or val) split of a face_distort dataset.

  python train/evaluate.py --ckpt runs/exp1/best.pt --data dataset/ --split val
  python train/evaluate.py --ckpt runs/exp1/best.pt --data dataset_a dataset_b --split val

When a row has yaw_deg, metrics are also reported in bins
0-10 / 10-20 / 20-30 / 30-45 / 45+ (absolute degrees). Rows with no yaw_deg
(typical of the frontal u9 set) are binned as "frontal".
"""
import argparse
import json
import math
import sys
from collections import defaultdict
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
from train.metrics import compute_metrics_each
from train.viz import make_grid, to_uint8_rgb


YAW_BINS = [
    ("frontal", None, None),   # missing yaw_deg
    ("0-10", 0.0, 10.0),
    ("10-20", 10.0, 20.0),
    ("20-30", 20.0, 30.0),
    ("30-45", 30.0, 45.0),
    ("45+", 45.0, None),
]


def yaw_bin_name(yaw):
    if yaw is None or (isinstance(yaw, float) and math.isnan(yaw)):
        return "frontal"
    a = abs(float(yaw))
    if a < 10.0:
        return "0-10"
    if a < 20.0:
        return "10-20"
    if a < 30.0:
        return "20-30"
    if a < 45.0:
        return "30-45"
    return "45+"


def _nanmean(xs):
    vals = [v for v in xs if v == v]  # not NaN
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", required=True,
                    help="one or more dataset roots (same flag as train.py)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None,
                    help="DataLoader workers (default 0 on Windows, 2 elsewhere)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None, help="optional folder for a pred grid PNG + metrics.json")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    ap.add_argument("--identity-map", nargs="*", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    model, cfg = load_run(args.ckpt, device)
    size = int(cfg["data"]["size"])
    dkw = dict(size=size, use_flow=True, use_landmarks=True,
               use_heatmaps=bool(cfg["model"].get("landmark_cond")),
               flip_p=0.0, color_jitter=0.0,
               include_identity=bool(cfg["data"].get("include_identity", True)),
               heatmap_sigma=float(cfg["data"].get("heatmap_sigma", 3.0)),
               gender=args.gender,
               identity_maps=args.identity_map,
               leak_fix=True)
    roots = args.data if len(args.data) > 1 else args.data[0]
    loader = make_loader(roots, args.split, batch=args.batch, workers=args.workers,
                         shuffle=False, **dkw)
    lpips_net = try_lpips(device)
    id_net = try_identity(device)

    overall = defaultdict(list)
    by_bin = defaultdict(lambda: defaultdict(list))
    n_items = 0
    grid = None
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(batch["x"], heatmaps=batch.get("heatmaps"))
            mets = compute_metrics_each(out, batch, lpips_net, id_net)
            yaw = batch.get("yaw_deg")
            n = batch["x"].size(0)
            for j in range(n):
                yaw_j = None
                if yaw is not None:
                    yv = float(yaw[j].detach().cpu())
                    if not math.isnan(yv):
                        yaw_j = yv
                bname = yaw_bin_name(yaw_j)
                for k, t in mets.items():
                    v = float(t[j].detach().cpu())
                    overall[k].append(v)
                    by_bin[bname][k].append(v)
                n_items += 1
            if grid is None:
                grid = make_grid(batch, out, max_n=8)
            if args.max_batches and (i + 1) >= args.max_batches:
                break

    mets = {k: _nanmean(vs) for k, vs in overall.items()}
    mets["n"] = n_items
    bins = {}
    for name, *_ in YAW_BINS:
        if name not in by_bin:
            continue
        bins[name] = {k: _nanmean(vs) for k, vs in by_bin[name].items()}
        bins[name]["n"] = len(next(iter(by_bin[name].values())))
    mets["by_yaw_bin"] = bins

    parts = [f"{k}={v:.4f}" for k, v in mets.items() if k not in ("by_yaw_bin", "n")]
    print(" ".join(parts) + f"  (n={n_items})")
    if bins:
        print("by yaw bin:")
        for name, *_ in YAW_BINS:
            if name not in bins:
                continue
            b = bins[name]
            keys = [k for k in ("l1", "psnr", "ssim", "nme", "lpips", "id_cos") if k in b]
            print("  " + name + "  " + " ".join(f"{k}={b[k]:.4f}" for k in keys) + f"  n={b['n']}")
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
