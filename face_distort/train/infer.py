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

from fdlib.landmarks import FaceMesh, ensure_model
from train.align import align_image, paste_back
from train.device import get_device
from train.flip_map import HEATMAP_IDX
from train.models import build_model
from train.warp import make_heatmaps, warp


def load_run(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("cfg") or yaml.safe_load(open(Path(ckpt_path).parent / "config.yaml", encoding="utf-8"))
    if cfg["model"].get("landmark_cond"):
        cfg["model"]["n_heatmaps"] = len(HEATMAP_IDX)
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


@torch.no_grad()

def adapted_strength(lm, base_strength, max_boost=0.6):
    """Raise strength when the aligned face already leans 'ordinary / less attractive'.

    Alignment fixes inter-iris distance, but residual cues (smaller eyes, longer
    philtrum, narrower mouth, heavier jaw, etc.) still vary. We compare a few
    ratios to a typical celebrity-like prototype and boost strength if the face
    already sits on the uglier side — so the model applies more correction where
    it used to under-fire. Needs no extra checkpoint. Tune with --adapt-boost.
    """
    from fdlib.distortions import face_geometry, load_real_prior
    g = face_geometry(lm)
    fw = max(g["fw"], 1e-6)
    ew = 0.5 * (g["eye_w"]["right"] + g["eye_w"]["left"]) / fw
    phil = g["philtrum_h"] / fw
    mw = g["mouth_w"] / fw
    mid = abs(g["mouth_c"][1] - g["eye_line"]) / fw
    from fdlib.landmarks import IDX as _IDX, GROUPS as _GROUPS
    eh = 0.5 * (
        (g["L"][_GROUPS["right_eye"], 1].max() - g["L"][_GROUPS["right_eye"], 1].min())
        + (g["L"][_GROUPS["left_eye"], 1].max() - g["L"][_GROUPS["left_eye"], 1].min())
    ) / fw
    nose_len = abs(g["nose_tip"][1] - g["eye_line"]) / fw
    chin_len = abs(g["L"][_IDX["CHIN"], 1] - g["mouth_c"][1]) / fw
    L = g["L"]
    forehead = abs(L[_IDX["FOREHEAD_TOP"], 1] - g["eye_line"]) / fw
    face_w = abs(L[280, 0] - L[50, 0]) / fw if len(L) > 280 else 0.78
    mid_x = 0.5 * (g["eye_c"]["left"][0] + g["eye_c"]["right"][0])
    nose_dev = (abs(g["nose_tip"][0] - mid_x) + abs(L[195, 0] - mid_x)) / (2.0 * fw) if len(L) > 195 else 0.0
    mouth_tilt = abs(float(L[_IDX["MOUTH_L"], 1] - L[_IDX["MOUTH_R"], 1]) / fw)
    prior = load_real_prior() or {}
    def _mu_sd(name, mu, sd):
        rec = prior.get(name) or {}
        return float(rec.get("mean", mu)), float(rec.get("clip_std") or rec.get("std") or sd)
    # Means of real aligned frontal faces; boost only on the less-attractive side of that mean.
    e_mu, e_sd = _mu_sd("eye_w", 0.1825, 0.021)
    eh_mu, eh_sd = _mu_sd("eye_h", 0.0641, 0.012)
    p_mu, p_sd = _mu_sd("philtrum", 0.0970, 0.028)
    m_mu, m_sd = _mu_sd("mouth_w", 0.4531, 0.078)
    d_mu, d_sd = _mu_sd("midface", 0.4349, 0.057)
    n_mu, n_sd = _mu_sd("nose_len", 0.3044, 0.045)
    c_mu, c_sd = _mu_sd("chin_len", 0.3520, 0.048)
    fh_mu, fh_sd = _mu_sd("forehead", 0.3534, 0.050)
    fw_mu, fw_sd = _mu_sd("face_w", 0.78, 0.040)
    nd_mu, nd_sd = _mu_sd("nose_dev", 0.015, 0.012)
    mt_mu, mt_sd = _mu_sd("mouth_tilt", 0.000, 0.012)
    excess = [
        max(0.0, (e_mu - ew) / max(e_sd, 1e-6)),          # smaller eyes (width)
        max(0.0, (eh_mu - eh) / max(eh_sd, 1e-6)),        # smaller eye opening
        max(0.0, (phil - p_mu) / max(p_sd, 1e-6)),        # longer philtrum
        max(0.0, (m_mu - mw) / max(m_sd, 1e-6)),          # narrower mouth
        max(0.0, (mid - d_mu) / max(d_sd, 1e-6)),         # longer midface
        max(0.0, (nose_len - n_mu) / max(n_sd, 1e-6)),    # longer nose
        max(0.0, (chin_len - c_mu) / max(c_sd, 1e-6)),    # longer / jutting chin
        max(0.0, (forehead - fh_mu) / max(fh_sd, 1e-6)),  # tall forehead
        max(0.0, (face_w - fw_mu) / max(fw_sd, 1e-6)),    # wide face
        max(0.0, (nose_dev - nd_mu) / max(nd_sd, 1e-6)),  # nose skew
        max(0.0, (mouth_tilt - mt_mu) / max(mt_sd, 1e-6)),# mouth tilt
    ]
    score = float(min(1.0, sum(excess) / 11.0 * 1.3))
    return base_strength * (1.0 + max_boost * score), score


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
    ap.add_argument("--adapt", action="store_true",
                    help="boost --strength when the face already sits on the less-attractive side of real-face means")
    ap.add_argument("--adapt-boost", type=float, default=0.6,
                    help="max relative boost for --adapt (0.6 => up to 1.6x strength)")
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

        strength = args.strength
        adapt_score = 0.0
        if args.adapt:
            lm_in = al.get("lm")
            if lm_in is None:
                print(f"note {p}: --adapt skipped (no landmarks)")
            else:
                strength, adapt_score = adapted_strength(lm_in, args.strength, args.adapt_boost)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x, heatmaps=hm, strength=strength)
        pred = out["pred"] if (getattr(model, "refine", None) is not None and not args.no_refine) else out["warped"]
        pred_bgr = cv2.cvtColor((pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                cv2.COLOR_RGB2BGR)
        # side-by-side of aligned crops
        pair = np.hstack([crop, pred_bgr])
        cap = np.zeros((28, pair.shape[1], 3), np.uint8)
        tag = f"strength={strength:g}" + (f" adapt={adapt_score:.2f}" if args.adapt else "")
        cv2.putText(cap, f"before                    after  ({tag})",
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
        extra = f"  strength={strength:.2f} adapt={adapt_score:.2f}" if args.adapt else ""
        print(f"wrote {stem}  yaw={al['yaw']:.3f}{extra}")
    mesh.close()


if __name__ == "__main__":
    main()
