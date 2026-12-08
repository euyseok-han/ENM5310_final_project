#!/usr/bin/env python3
"""v8.4y before/after preview of the far-side (receding half) warp on yawed faces.

For each yawed GT it renders the SAME sampled distortion twice (--far-side-mode v84 vs foreshorten) and shows
GT | v84 x | v84y x | |flow| v84 | |flow| v84y  (same colour scale; white line = face midline).
Row title: yaw, far/near outward px at the cheek contour, and the relative far/near ratio.

  python face_distort\\preview_far_side.py --input dataset\\gt_faces\\celeb_female_yaw --out preview\\v84y_far ^
      --min-yaw-deg 25 --max-yaw-deg 45 --limit 8 --gender female --seed 1 [--width-max]
"""
import argparse, os, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from fdlib import distortions as D
from fdlib import pose3d as P3
from fdlib.landmarks import FaceMesh, ensure_model
from fdlib.pipeline import INTERP, build_field_3d, load_and_align
from generate_dataset import list_images
from make_preview import label


def _text(img, s, y=14, sc=0.4):
    cv2.putText(img, s, (4, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (4, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def flow_vis(base, d, size, vmax, pts):
    mag = np.linalg.norm(d, axis=-1)
    mag = cv2.resize(mag, (size, size), interpolation=cv2.INTER_LINEAR)
    c = cv2.applyColorMap(np.clip(mag / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = cv2.addWeighted(base, 0.45, c, 0.55, 0)
    mid = pts[P3._MIDLINE]
    a, b = np.polyfit(mid[:, 1], mid[:, 0], 1)
    cv2.line(out, (int(a * 0 + b), 0), (int(a * (size - 1) + b), size - 1), (255, 255, 255), 1, cv2.LINE_AA)
    return out


def contour_stats(pts, d, size):
    """near/far outward px at the cheek (93/323) + jaw (172/397) contours and relative far/near ratio."""
    mid = pts[P3._MIDLINE]
    a, b = np.polyfit(mid[:, 1], mid[:, 0], 1)
    res = []
    for i, j in ((93, 323), (172, 397)):
        rec = []
        for k in (i, j):
            x, y = float(pts[k, 0]), float(pts[k, 1]); m = a * y + b
            sg = 1.0 if x >= m else -1.0
            rec.append((abs(x - m), sg * float(D.sample_field(d, np.array([[x, y]]), size)[0][0])))
        (ha, oa), (hb, ob) = rec
        (hn, on), (hf, of) = ((ha, oa), (hb, ob)) if ha >= hb else ((hb, ob), (ha, oa))
        res.append((on, of, (of / max(hf, 1.0)) / (on / hn) if abs(on) > 1e-3 else float("nan")))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=8); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--thumb", type=int, default=300); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="female")
    ap.add_argument("--min-yaw-deg", type=float, default=25.0); ap.add_argument("--max-yaw-deg", type=float, default=45.0)
    ap.add_argument("--max-pad", type=float, default=0.35)
    ap.add_argument("--width-max", action="store_true", help="isolate face/cheek/jaw width at their caps instead of a natural sample")
    ap.add_argument("--min-jac", type=float, default=0.5)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "face_landmarker.task"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    size = a.size
    cfg = dict(size=size, supersample=2, grid=size // 2, eye_dist=0.25, eye_y=0.40, max_yaw=1.0, max_pad=a.max_pad,
               fh_factor=0.5, interp="lanczos4", min_jac=a.min_jac, realism_clip=2.75, pose3d=True,
               min_yaw_deg=a.min_yaw_deg, max_yaw_deg=a.max_yaw_deg, no_far_damp=False, clip_prior=None, morph_scale=1.0)
    g = a.gender if a.gender in ("male", "female") else ""
    cfg["clip_prior"] = D.load_real_prior(gender=g)
    spec = D.spec_for_gender(g, D.spec_for_preset("natural", D.DEFAULT_SPEC)) if g else D.spec_for_preset("natural", D.DEFAULT_SPEC)
    mesh = FaceMesh(ensure_model(a.model), with_pose=True)
    rows, kept, summ = [], 0, []
    for i, path in enumerate(list_images(a.input)):
        if kept >= a.limit:
            break
        al = load_and_align(path, cfg, mesh)
        if isinstance(al, str):
            continue
        yaw = float(al["yaw_deg"])
        rng = np.random.default_rng([a.seed, i, 84])
        if a.width_max:
            P = dict(active=["face_width", "cheek_width", "jaw_width"], face_width=0.036, cheek_width=0.028, jaw_width=0.038)
            tier = 1.0
        else:
            P = D.sample_params(rng, spec, D.parse_severity("natural")(rng), 1.0, sample_all=True, sigma_scale=0.30,
                                force_sign=dict(D.UPDATE3_LOCKS), gender=g, width_asym_prob=0.18)
            for k in ("face_width", "cheek_width", "jaw_width"):    # make sure the width axes are visible in the preview
                if not P.get(k):
                    P[k] = {"face_width": 0.030, "cheek_width": 0.022, "jaw_width": 0.030}[k]
                    P["active"] = list(P.get("active") or []) + [k]
            tier = 1.0
        ds, xs, st = {}, {}, {}
        for mode in ("v84", "foreshorten"):
            cfg["far_side_mode"] = mode
            d, rscale, rinfo, _ = build_field_3d(al, P, cfg)
            d = (d * tier).astype(np.float32)
            d, fscale, jmin = D.scale_field_to_jac(d, size, min_jac=a.min_jac)
            u, _ = D.invert_flow(d, size)
            xs[mode] = D.apply_pull_map(al["crop_ws"], u, size, cfg["supersample"], INTERP[cfg["interp"]])
            ds[mode] = d
            st[mode] = contour_stats(al["pts3_y"], d, size) + [float(jmin)]
        vmax = max(float(np.linalg.norm(ds["v84"], axis=-1).max()), 1e-3) * 0.8
        T = a.thumb
        y = al["crop"]
        name = os.path.splitext(os.path.basename(path))[0][:24]
        cs, cf = st["v84"][0], st["foreshorten"][0]
        row = np.hstack([
            label(cv2.resize(y, (T, T)), f"GT {name} yaw={yaw:.0f}", 0.36),
            label(cv2.resize(xs["v84"], (T, T)), "v8.4 (before)", 0.4),
            label(cv2.resize(xs["foreshorten"], (T, T)), "v8.4y (after)", 0.4),
            label(cv2.resize(flow_vis(y, ds["v84"], size, vmax, al["pts3_y"]), (T, T)), f"|flow| v84 far/near rel={cs[2]:.2f}", 0.34),
            label(cv2.resize(flow_vis(y, ds["foreshorten"], size, vmax, al["pts3_y"]), (T, T)), f"|flow| v84y far/near rel={cf[2]:.2f}", 0.34),
        ])
        rows.append(row)
        summ.append((name, yaw, cs, cf))
        print(f"{name:26s} yaw={yaw:6.1f}  cheek near/far px v84 {cs[0]:.1f}/{cs[1]:.1f} rel={cs[2]:.2f}   "
              f"v84y {cf[0]:.1f}/{cf[1]:.1f} rel={cf[2]:.2f}   J={st['foreshorten'][-1]:.2f}")
        kept += 1
    mesh.close()
    if not rows:
        sys.exit("no faces aligned (check yaw range / folder)")
    tag = "widthmax" if a.width_max else "natural"
    out = os.path.join(a.out, f"far_side_before_after_{tag}.jpg")
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", out)


if __name__ == "__main__":
    main()
