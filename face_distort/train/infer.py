#!/usr/bin/env python3
"""Run a trained model on one or more in-the-wild photos (normal faces).

  python train/infer.py --ckpt runs/exp1/best.pt --input photo.jpg --strength 1.2 --out-dir out_infer

Aligns with the same MediaPipe + iris crop as the generator, predicts flow, warps
with `--strength` (0 = no change, 1 = trained magnitude, 2 = exaggerated), and
optionally pastes the result back into the original frame.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from fdlib.landmarks import FaceMesh, ensure_model
from train.align import align_image, paste_back
from train.device import get_device
from train.flip_map import HEATMAP_IDX
from train.models import build_model
from train.warp import make_heatmaps, warp


def load_run(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("cfg") or yaml.safe_load(open(Path(ckpt_path).parent / "config.yaml"))
    if cfg["model"].get("landmark_cond"):
        cfg["model"]["n_heatmaps"] = len(HEATMAP_IDX)
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_crop(model, cfg, crop_bgr, device, strength, use_refine=True):
    size = int(cfg["data"]["size"])
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA if rgb.shape[0] > size else cv2.INTER_CUBIC)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    hm = None
    if cfg["model"].get("landmark_cond"):
        # detect landmarks on the (already aligned) crop, at `size`
        # caller may pass them; otherwise skip (zeros) — infer script detects below
        pass
    out = model(x, heatmaps=hm, strength=strength)
    pred = out["pred"] if use_refine else out["warped"]
    # when strength != 1, FlowUNet already scaled the flow; refine still runs on the
    # strength-scaled warp, which is what we want.
    img = (pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    flow = out["flow"][0].cpu()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), flow, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="image file or a directory of images")
    ap.add_argument("--out-dir", default="infer_out")
    ap.add_argument("--strength", type=float, default=1.0, help="flow scale, typically 0..2")
    ap.add_argument("--no-refine", action="store_true", help="geometry only: skip the residual refine head")
    ap.add_argument("--no-paste", action="store_true", help="don't paste back into the original frame")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-yaw", type=float, default=1.0, help="lenient by default so casual photos aren't refused")
    ap.add_argument("--size", type=int, default=None, help="override the checkpoint's crop size (not recommended)")
    args = ap.parse_args()

    device = get_device(args.device)
    model, cfg = load_run(args.ckpt, device)
    if args.size:
        cfg["data"]["size"] = args.size
    size = int(cfg["data"]["size"])
    mesh = FaceMesh(ensure_model())
    inp = Path(args.input)
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}) if inp.is_dir() else [inp]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"skip {p}: unreadable")
            continue
        al = align_image(bgr, mesh, size, max_yaw=args.max_yaw)
        if isinstance(al, str):
            print(f"skip {p}: {al}")
            continue
        crop = al["crop"]
        # landmark-conditioned models need heatmaps of the input crop
        if cfg["model"].get("landmark_cond"):
            lm = al["lm"]
            if lm is None:
                print(f"skip {p}: no landmarks on aligned crop (needed for landmark_cond)")
                continue
            hm = make_heatmaps(torch.tensor(lm, dtype=torch.float32).unsqueeze(0),
                               size, float(cfg["data"].get("heatmap_sigma", 3.0)), HEATMAP_IDX).to(device)
        else:
            hm = None

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x, heatmaps=hm, strength=args.strength)
        pred = out["pred"] if (getattr(model, "refine", None) is not None and not args.no_refine) else out["warped"]
        pred_bgr = cv2.cvtColor((pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                cv2.COLOR_RGB2BGR)
        # side-by-side of aligned crops
        pair = np.hstack([crop, pred_bgr])
        cap = np.zeros((28, pair.shape[1], 3), np.uint8)
        cv2.putText(cap, f"before                    after  (strength={args.strength:g})",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vis = np.vstack([cap, pair])
        stem = p.stem
        cv2.imwrite(str(out_dir / f"{stem}_before_after.png"), vis)
        cv2.imwrite(str(out_dir / f"{stem}_aligned_out.png"), pred_bgr)
        if not args.no_paste:
            pasted = paste_back(pred_bgr, bgr, al["M"])
            full = np.hstack([bgr, pasted]) if bgr.shape[0] == pasted.shape[0] else pasted
            cv2.imwrite(str(out_dir / f"{stem}_pasted.png"), pasted)
            cv2.imwrite(str(out_dir / f"{stem}_full_before_after.png"), full)
        print(f"wrote {stem}  yaw={al['yaw']:.3f}")
    mesh.close()


if __name__ == "__main__":
    main()
