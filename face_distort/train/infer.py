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
from train.align import align_image, paste_back, grey_invalid, flow_validity_weight, face_blend_mask
from train.image_io import imread, imwrite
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

def _smooth_cap(x, lo, hi):
    """1 when |x| (or x if already >=0) <= lo, 0 when >= hi, smoothstep in between."""
    t = (float(x) - float(lo)) / max(float(hi) - float(lo), 1e-6)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    s = t * t * (3.0 - 2.0 * t)
    return 1.0 - s


def adapted_strength(lm, base_strength, max_boost=0.6,
                     yaw_deg=None, valid=None, pts3=None,
                     yaw_full=15.0, yaw_zero=40.0, pad_zero=0.18):
    """Raise strength when the aligned face already leans 'ordinary / less attractive'.

    Alignment fixes inter-iris distance, but residual cues (smaller eyes, longer
    philtrum, narrower mouth, heavier jaw, etc.) still vary. We compare a few
    ratios to a typical celebrity-like prototype and boost strength if the face
    already sits on the uglier side — so the model applies more correction where
    it used to under-fire. Needs no extra checkpoint. Tune with --adapt-boost.

    On turned heads or edge-of-frame crops the same ratios are biased (2D
    face-width shrinks with yaw, a missing jaw edge looks like a long chin),
    which used to push --adapt to its cap (adapt=1, strength=2.08 from a 1.3
    base). The boost is therefore scaled by a smooth cap:
      * full boost at |yaw| <= yaw_full (default 15°), tapering to 0 by yaw_zero (40°)
      * full boost at 0% face-weighted out-of-frame, tapering to 0 by pad_zero (18%)
    The two factors multiply. Strength is never reduced below `base_strength`.
    Frontal, in-frame faces keep cap=1 and use the original 2D landmarks, so
    their strength is unchanged.

    When |yaw| > 2° and 3D landmarks are available, ratios are measured on the
    head-canonical (yaw-undone) projection, which is cheap and removes the
    foreshortening bias; the cap still applies on top.
    """
    from train.align import face_pad_fraction

    info = dict(yaw_deg=None, pad=0.0, cap=1.0, cap_yaw=1.0, cap_pad=1.0,
                used_canonical=False, score=0.0, raw_strength=None)

    # --- pose / pad ---
    yd = None if yaw_deg is None else float(yaw_deg)
    if yd is None and pts3 is not None:
        try:
            from fdlib import pose3d as P3
            yd = float(P3.symmetry_frame(pts3)["yaw_deg"])
        except Exception:
            yd = None
    if yd is None and lm is not None:
        # last resort: 2D yaw_ratio (~33° per unit; same calibration as measure_yaw)
        try:
            from fdlib.landmarks import yaw_ratio
            yd = float(yaw_ratio(np.asarray(lm))) * 33.0
        except Exception:
            yd = None
    info["yaw_deg"] = yd
    pad = 0.0
    if valid is not None:
        pad = face_pad_fraction(valid, lm, size=int(getattr(valid, "shape", [0])[0] or 0) or None)
    info["pad"] = float(pad)

    def _score(L_pts):
        from fdlib.distortions import face_geometry, load_real_prior
        from fdlib.landmarks import IDX as _IDX, GROUPS as _GROUPS
        g = face_geometry(L_pts)
        fw = max(g["fw"], 1e-6)
        ew = 0.5 * (g["eye_w"]["right"] + g["eye_w"]["left"]) / fw
        phil = g["philtrum_h"] / fw
        mw = g["mouth_w"] / fw
        mid = abs(g["mouth_c"][1] - g["eye_line"]) / fw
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
            max(0.0, (e_mu - ew) / max(e_sd, 1e-6)),
            max(0.0, (eh_mu - eh) / max(eh_sd, 1e-6)),
            max(0.0, (phil - p_mu) / max(p_sd, 1e-6)),
            max(0.0, (m_mu - mw) / max(m_sd, 1e-6)),
            max(0.0, (mid - d_mu) / max(d_sd, 1e-6)),
            max(0.0, (nose_len - n_mu) / max(n_sd, 1e-6)),
            max(0.0, (chin_len - c_mu) / max(c_sd, 1e-6)),
            max(0.0, (forehead - fh_mu) / max(fh_sd, 1e-6)),
            max(0.0, (face_w - fw_mu) / max(fw_sd, 1e-6)),
            max(0.0, (nose_dev - nd_mu) / max(nd_sd, 1e-6)),
            max(0.0, (mouth_tilt - mt_mu) / max(mt_sd, 1e-6)),
        ]
        return float(min(1.0, sum(excess) / 11.0 * 1.3))

    score_2d = _score(lm)
    score = score_2d
    if pts3 is not None and yd is not None and abs(yd) > float(yaw_full):
        try:
            from fdlib import pose3d as P3
            fr = P3.symmetry_frame(pts3)
            Lc, _ = P3.canonical_landmarks(pts3, fr)
            score_can = _score(Lc)
            # blend over 5° past yaw_full so strength does not jump at the threshold
            tblend = (abs(yd) - float(yaw_full)) / 5.0
            tblend = 0.0 if tblend < 0.0 else (1.0 if tblend > 1.0 else tblend)
            sblend = tblend * tblend * (3.0 - 2.0 * tblend)
            score = (1.0 - sblend) * score_2d + sblend * score_can
            info["used_canonical"] = True
            info["score_2d"] = score_2d
            info["score_can"] = score_can
        except Exception:
            score = score_2d
    raw = float(base_strength) * (1.0 + float(max_boost) * score)
    cap_yaw = 1.0 if yd is None else _smooth_cap(abs(yd), yaw_full, yaw_zero)
    cap_pad = _smooth_cap(pad, 0.0, pad_zero) if pad_zero > 0 else 1.0
    cap = float(cap_yaw * cap_pad)
    strength = float(base_strength) * (1.0 + float(max_boost) * score * cap)
    # adapt only boosts; never go below the requested base
    if strength < float(base_strength):
        strength = float(base_strength)
    info.update(score=score, raw_strength=raw, cap=cap, cap_yaw=float(cap_yaw), cap_pad=float(cap_pad))
    return strength, score, info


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


def fullres_alpha(lm, size, valid=None, feather=0.04):
    """Crop-space face weight for the --full-res path; same mask paste_back builds."""
    sig = max(6.0, float(feather) * size * 1.5)
    alpha = face_blend_mask(lm, size, valid=valid, blur_frac=max(0.08, sig / max(size, 1)))
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(3.0, sig * 0.5))
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def fullres_warp(orig_bgr, flow, M, alpha=None, flow_interp=cv2.INTER_CUBIC,
                 interp=cv2.INTER_CUBIC):
    """Apply a crop-space backward flow to the ORIGINAL photo with ONE remap.

    flow  : (2,S,S) float, crop pixels, train/warp.py convention
            out_crop[p] = in_crop[p + flow[p]]  (ch0 = dx right, ch1 = dy down).
    M     : 2x3, ORIGINAL pixel -> crop pixel (al["M"]).
    alpha : (S,S) face weight in [0,1] in crop space; the displacement is faded by it
            (displacement -> 0 outside the face, so no image blending / ghosting).

    For original pixel q: c = M q, d = flow(c) * alpha(c). The sampling position is
    M^-1 (c + d) = q + A^-1 d  (A = linear part of M), so a zero flow gives the
    identity map exactly (bit-identical output). Only the crop's bounding box in the
    original is processed.
    """
    flow = np.asarray(flow, np.float32)
    S = flow.shape[-1]
    h, w = orig_bgr.shape[:2]
    M = np.asarray(M, np.float64)
    A = M[:, :2]
    Ainv = np.linalg.inv(A)
    d = flow if alpha is None else flow * np.asarray(alpha, np.float32)[None]
    # bounding box of the crop square in original pixels
    corners = np.array([[0, 0], [S - 1, 0], [0, S - 1], [S - 1, S - 1]], np.float64)
    q = (corners - M[:, 2]) @ Ainv.T
    pad = 3
    x0 = max(int(np.floor(q[:, 0].min())) - pad, 0)
    y0 = max(int(np.floor(q[:, 1].min())) - pad, 0)
    x1 = min(int(np.ceil(q[:, 0].max())) + pad + 1, w)
    y1 = min(int(np.ceil(q[:, 1].max())) + pad + 1, h)
    if x1 <= x0 or y1 <= y0:
        return orig_bgr.copy()
    rw, rh = x1 - x0, y1 - y0
    # ROI pixel (u,v) -> crop: M @ (u+x0, v+y0, 1); sample crop-space flow there
    Mroi = M.copy()
    Mroi[:, 2] = A @ np.array([x0, y0], np.float64) + M[:, 2]
    dd = np.ascontiguousarray(d.transpose(1, 2, 0))        # S,S,2
    dq = cv2.warpAffine(dd, Mroi, (rw, rh), flags=flow_interp | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)   # (rh,rw,2) crop-space d
    dq = dq.astype(np.float64)
    dox = Ainv[0, 0] * dq[..., 0] + Ainv[0, 1] * dq[..., 1]
    doy = Ainv[1, 0] * dq[..., 0] + Ainv[1, 1] * dq[..., 1]
    gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    mapx = (gx + dox).astype(np.float32)
    mapy = (gy + doy).astype(np.float32)
    roi = cv2.remap(orig_bgr, mapx, mapy, interp, borderMode=cv2.BORDER_REFLECT)
    out = orig_bgr.copy()
    out[y0:y1, x0:x1] = roi
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="image file or a directory of images")
    ap.add_argument("--out-dir", default="infer_out")
    ap.add_argument("--strength", type=float, default=1.0, help="flow scale, typically 0..2")
    ap.add_argument("--no-refine", action="store_true", help="geometry only: skip the residual refine head")
    ap.add_argument("--debug-images", action="store_true",
                    help="also write the aligned-crop / paste-back images (before_after, aligned_out, pasted, "
                         "full_before_after). Default: only <stem>_fullres.png and <stem>_before_after_fullres.png")
    ap.add_argument("--full-res", action="store_true", help="(no-op, kept for old commands) full-res is always written")
    ap.add_argument("--no-paste", action="store_true", help="(no-op, kept for old commands)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-yaw", type=float, default=1.0, help="lenient by default so casual photos aren't refused")
    ap.add_argument("--size", type=int, default=None, help="override the checkpoint's crop size (not recommended)")
    ap.add_argument("--adapt", action="store_true",
                    help="boost --strength when the face already sits on the less-attractive side of real-face means")
    ap.add_argument("--adapt-boost", type=float, default=0.6,
                    help="max relative boost for --adapt (0.6 => up to 1.6x strength)")
    ap.add_argument("--adapt-yaw-full", type=float, default=15.0,
                    help="with --adapt: full boost up to this |yaw| in degrees")
    ap.add_argument("--adapt-yaw-zero", type=float, default=40.0,
                    help="with --adapt: boost reaches 0 at this |yaw| in degrees")
    ap.add_argument("--adapt-pad-zero", type=float, default=0.18,
                    help="with --adapt: boost reaches 0 when this fraction of the "
                         "face (jaw-weighted) is out of frame")
    args = ap.parse_args()

    device = get_device(args.device)
    model, cfg = load_run(args.ckpt, device)
    if args.size:
        cfg["data"]["size"] = args.size
    size = int(cfg["data"]["size"])
    mesh = FaceMesh(ensure_model(), with_pose=True)
    inp = Path(args.input)
    paths = sorted(p for p in inp.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}) if inp.is_dir() else [inp]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in paths:
        bgr = imread(p, cv2.IMREAD_COLOR)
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
        adapt_info = {}
        if args.adapt:
            lm_in = al.get("lm")
            if lm_in is None:
                print(f"note {p}: --adapt skipped (no landmarks)")
            else:
                strength, adapt_score, adapt_info = adapted_strength(
                    lm_in, args.strength, args.adapt_boost,
                    yaw_deg=al.get("yaw_deg"), valid=al.get("valid"), pts3=al.get("pts3"),
                    yaw_full=args.adapt_yaw_full, yaw_zero=args.adapt_yaw_zero,
                    pad_zero=args.adapt_pad_zero)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x, heatmaps=hm, strength=strength)
        pred = out["pred"] if (getattr(model, "refine", None) is not None and not args.no_refine) else out["warped"]
        pred_bgr = cv2.cvtColor((pred[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                cv2.COLOR_RGB2BGR)
        # Zero / attenuate flow in (and near) out-of-frame pixels, then re-warp so
        # the padded fill cannot pull the face. Use the refined pred only in the
        # valid interior.
        valid = al.get("valid")
        if valid is not None and float(valid.mean()) < 0.999 and out.get("flow") is not None:
            from train.warp import warp as _warp
            w = flow_validity_weight(valid, size=size)
            wt = torch.from_numpy(w).to(device=device, dtype=torch.float32)
            flow_att = out["flow"] * wt.view(1, 1, *wt.shape)
            rewarp = _warp(x, flow_att)
            re_bgr = cv2.cvtColor((rewarp[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                  cv2.COLOR_RGB2BGR)
            mix = w[..., None].astype(np.float32)
            pred_bgr = np.clip(re_bgr.astype(np.float32) * (1.0 - mix) + pred_bgr.astype(np.float32) * mix,
                               0, 255).astype(np.uint8)
        stem = p.stem
        # default output: the flow mapped into the ORIGINAL photo (no resampling of the crop)
        flow_fr = out["flow"][0]
        if valid is not None and float(valid.mean()) < 0.999:
            wv = torch.from_numpy(flow_validity_weight(valid, size=size)).to(flow_fr.device, torch.float32)
            flow_fr = flow_fr.float() * wv.view(1, *wv.shape)
        alpha_fr = fullres_alpha(al.get("lm"), size, valid=valid)
        fr = fullres_warp(bgr, flow_fr.float().cpu().numpy(), al["M"], alpha_fr)
        imwrite(out_dir / f"{stem}_fullres.png", fr)
        full_fr = np.hstack([bgr, fr]) if bgr.shape[0] == fr.shape[0] else fr
        imwrite(out_dir / f"{stem}_before_after_fullres.png", full_fr)
        if args.debug_images:
            # aligned-crop side-by-side: grey out padding (never the mirrored fill)
            before_vis = grey_invalid(crop, valid) if valid is not None else crop
            after_vis = grey_invalid(pred_bgr, valid) if valid is not None else pred_bgr
            pair = np.hstack([before_vis, after_vis])
            cap = np.zeros((28, pair.shape[1], 3), np.uint8)
            if args.adapt and adapt_info:
                yd = adapt_info.get("yaw_deg")
                yd_s = f"{yd:.0f}" if yd is not None else "?"
                tag = (f"strength={strength:.2f} adapt={adapt_score:.2f} "
                       f"cap={adapt_info['cap']:.2f} yaw={yd_s} pad={adapt_info['pad']:.2f}")
            else:
                tag = f"strength={strength:g}"
            cv2.putText(cap, f"before                    after  ({tag})",
                        (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            imwrite(out_dir / f"{stem}_before_after.png", np.vstack([cap, pair]))
            imwrite(out_dir / f"{stem}_aligned_out.png", pred_bgr)
            pasted = paste_back(pred_bgr, bgr, al["M"], valid=valid, lm=al.get("lm"))
            full = np.hstack([bgr, pasted]) if bgr.shape[0] == pasted.shape[0] else pasted
            imwrite(out_dir / f"{stem}_pasted.png", pasted)
            imwrite(out_dir / f"{stem}_full_before_after.png", full)
        if args.adapt:
            yd = adapt_info.get("yaw_deg")
            yd_s = f"{yd:.1f}" if yd is not None else "?"
            extra = (f"  strength={strength:.2f} adapt={adapt_score:.2f} "
                     f"cap={adapt_info.get('cap', 1):.2f} yaw={yd_s} "
                     f"pad={adapt_info.get('pad', 0):.3f}")
        else:
            extra = ""
        print(f"wrote {stem}  yaw_ratio={al['yaw']:.3f}{extra}")
    mesh.close()


if __name__ == "__main__":
    main()
