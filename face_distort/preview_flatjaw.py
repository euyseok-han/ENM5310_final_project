#!/usr/bin/env python3
"""Preview the update12 flat-jawline distortion on a folder of faces.

  python preview_flatjaw.py --input dataset/gt_faces/celeb_female_yaw --out preview_flatjaw \\
      --force-flatjaw --flatjaw-strength 1.0 --isolate --limit 12

Columns: GT | distorted | jawline + field overlay (green = GT jaw, red = distorted).
Use --pose3d --min-yaw-deg 20 to preview turned heads (field is built in the
frontalized frame, same as generate_dataset.py --pose3d).
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from fdlib import distortions as D
from fdlib.landmarks import GROUPS, IDX, FaceMesh, ensure_model
from fdlib.pipeline import INTERP, build_field_3d, load_and_align
from generate_dataset import list_images
from make_preview import label

JAW = GROUPS["jawline"]


def _pt(p):
    return tuple(np.round(p).astype(int))


def overlay(y_img, d, lm, size, alpha=0.55):
    """GT image with jaw contours + a warped grid on the lower face."""
    vis = y_img.copy()
    lm_x = lm + D.sample_field(d, lm, size)
    # faint regular grid, warped by the pull map (shows smoothness)
    G = 16
    xs = np.linspace(0, size - 1, G)
    ys = np.linspace(int(0.45 * size), size - 1, 10)
    # sample dest: y(p) = x(p+d) so a GT point p moves to p+d in the distorted image.
    # Draw source grid (GT) in dark, destination in cyan so the field is readable on GT.
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2).astype(np.float32)
    dest = grid + D.sample_field(d, grid, size)
    def _lines(pts, color, w=1):
        pts = pts.reshape(len(ys), len(xs), 2)
        for r in range(pts.shape[0]):
            for c in range(pts.shape[1] - 1):
                cv2.line(vis, _pt(pts[r, c]), _pt(pts[r, c + 1]), color, w, cv2.LINE_AA)
        for c in range(pts.shape[1]):
            for r in range(pts.shape[0] - 1):
                cv2.line(vis, _pt(pts[r, c]), _pt(pts[r + 1, c]), color, w, cv2.LINE_AA)
    _lines(grid, (40, 40, 40), 1)
    _lines(dest, (200, 180, 40), 1)
    for a, b in zip(JAW, JAW[1:]):
        cv2.line(vis, _pt(lm[a]), _pt(lm[b]), (60, 200, 60), 2, cv2.LINE_AA)
        cv2.line(vis, _pt(lm_x[a]), _pt(lm_x[b]), (40, 40, 230), 2, cv2.LINE_AA)
    return vis


def force_params(spec, strength, isolate, rng, gender, sigma_scale, severity="natural"):
    sev = 1.0 if isolate else D.parse_severity(severity)(rng)
    if isolate:
        P = {k: 0.0 for k in spec}
        P["active"] = ["flat_jawline"]
        P["severity"] = 1.0
        P["gender"] = gender or ""
        # z=1.15 = mid-range of the natural sampler, so this matches a typical on-sample
        amt = float(spec["flat_jawline"]["sigma"]) * float(sigma_scale) * 1.15
        P["flat_jawline"] = round(min(amt, float(D.FLAT_JAW_AMT_MAX)), 5)
        return P
    # natural mix, then force the axis on at a typical natural z
    P = D.sample_params(
        rng, spec, sev, 1.0, gender=gender or "",
        sample_all=True, sigma_scale=float(sigma_scale), strength_clip=2.0,
        reverse_frac=0.0, force_sign=dict(D.UPDATE3_LOCKS),
    )
    # overwrite whatever Bernoulli decided
    z = 1.15  # mid-range visible, not a tail
    amt = float(spec["flat_jawline"]["sigma"]) * float(sigma_scale) * float(sev) * z
    P["flat_jawline"] = round(min(amt, float(D.FLAT_JAW_AMT_MAX)), 5)
    if "flat_jawline" not in P.get("active", []):
        P["active"] = list(P.get("active") or []) + ["flat_jawline"]
    D._damp_competing_flat_jawline(P)
    return P


def build_d(al, P, cfg, pose3d):
    size, G = cfg["size"], cfg["grid"]
    n_sigma = float(cfg.get("realism_clip") or 0)
    if pose3d:
        d, rscale, rinfo, _ = build_field_3d(al, P, cfg)
    else:
        d, rscale, rinfo = D.build_and_clip_grouped(
            D.face_geometry(al["lm_y"]), P, al["lm_y"], size, G, cfg["fh_factor"],
            n_sigma, prior=cfg.get("clip_prior"))
    dfield, fscale, jmin = D.scale_field_to_jac(d, size, min_jac=float(cfg["min_jac"]))
    return dfield, rscale, fscale, jmin


def render(al, d, cfg):
    u, resid = D.invert_flow(d, cfg["size"])
    x = D.apply_pull_map(al["crop_ws"], u, cfg["size"], cfg["supersample"], INTERP[cfg["interp"]])
    return x, resid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of GT face images")
    ap.add_argument("--out", required=True, help="output folder for preview grids")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--thumb", type=int, default=280)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="female")
    ap.add_argument("--force-flatjaw", action="store_true", default=True,
                    help="force the axis on (default for this preview script)")
    ap.add_argument("--no-force-flatjaw", dest="force_flatjaw", action="store_false")
    ap.add_argument("--flatjaw-strength", type=float, default=1.0)
    ap.add_argument("--flatjaw-prob", type=float, default=1.0,
                    help="only used when --no-force-flatjaw; default 1 so previews show the axis")
    ap.add_argument("--isolate", action="store_true", default=True,
                    help="apply only flat_jawline (default, easiest to eyeball)")
    ap.add_argument("--with-natural", dest="isolate", action="store_false",
                    help="flat_jawline on top of a natural all-on mix")
    ap.add_argument("--sigma-scale", type=float, default=0.30)
    ap.add_argument("--severity", default="natural")
    ap.add_argument("--realism-clip", type=float, default=0.0,
                    help="0=off for isolated previews so the shape is visible; use 2.75 to match generate")
    ap.add_argument("--min-jac", type=float, default=0.5)
    ap.add_argument("--pose3d", action="store_true")
    ap.add_argument("--min-yaw-deg", type=float, default=0.0)
    ap.add_argument("--max-yaw-deg", type=float, default=45.0)
    ap.add_argument("--max-pad", type=float, default=0.35)
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    imgs = list_images(args.input)
    if not imgs:
        sys.exit(f"no images in {args.input}")

    spec = D.spec_for_preset(args.severity, D.DEFAULT_SPEC)
    if args.gender in ("male", "female"):
        spec = D.spec_for_gender(args.gender, spec)
    spec = D.apply_flatjaw_overrides(spec, prob=args.flatjaw_prob, strength=args.flatjaw_strength)

    size = args.size
    cfg = dict(size=size, supersample=2, grid=size // 2, eye_dist=0.25, eye_y=0.40,
               max_yaw=1.0 if args.pose3d else 0.30, max_pad=args.max_pad,
               fh_factor=0.5, interp="lanczos4", min_jac=args.min_jac,
               realism_clip=args.realism_clip, pose3d=bool(args.pose3d),
               min_yaw_deg=args.min_yaw_deg, max_yaw_deg=args.max_yaw_deg,
               no_far_damp=False, clip_prior=None)
    if args.realism_clip and args.realism_clip > 0:
        g = args.gender if args.gender in ("male", "female") else ""
        cfg["clip_prior"] = D.load_real_prior(gender=g)

    model = ensure_model(args.model)
    mesh = FaceMesh(model, with_pose=bool(args.pose3d))
    T = args.thumb
    rows, stats = [], []
    kept = 0
    for i, path in enumerate(imgs):
        if kept >= args.limit:
            break
        al = load_and_align(path, cfg, mesh)
        if isinstance(al, str):
            continue
        yaw = float(al.get("yaw_deg") or 0.0)
        rng = np.random.default_rng([args.seed, i, 12])
        if args.force_flatjaw:
            P = force_params(spec, args.flatjaw_strength, args.isolate, rng,
                             args.gender if args.gender != "all" else "", args.sigma_scale, args.severity)
        else:
            sev = D.parse_severity(args.severity)(rng)
            P = D.sample_params(rng, spec, sev, 1.0,
                                gender=args.gender if args.gender != "all" else "",
                                sample_all=True, sigma_scale=args.sigma_scale)
            if float(P.get("flat_jawline") or 0) == 0:
                continue
        d, rscale, fscale, jmin = build_d(al, P, cfg, args.pose3d)
        x, resid = render(al, d, cfg)
        y = al["crop"]
        ov = overlay(y, d, al["lm_y"], size)
        tag = (f"flatjaw={P['flat_jawline']:.4f} J={jmin:.2f} "
               f"yaw={yaw:.1f} rs={rscale:.2f} fs={fscale:.2f}")
        name = Path(path).stem[:28]
        row = np.hstack([
            label(cv2.resize(y, (T, T)), f"GT {name}", 0.38),
            label(cv2.resize(x, (T, T)), tag, 0.32),
            label(cv2.resize(ov, (T, T)), "green=GT jaw  red=x", 0.36),
        ])
        rows.append(row)
        stats.append(dict(path=path, yaw=yaw, flatjaw=float(P["flat_jawline"]),
                          jacobian_min=jmin, realism_scale=float(rscale),
                          jac_scale=float(fscale), residual=float(resid),
                          max_disp=float(np.linalg.norm(d, axis=-1).max())))
        kept += 1
        print(f"{name:28s} yaw={yaw:6.1f} flatjaw={P['flat_jawline']:.4f} "
              f"Jmin={jmin:.3f} max|d|={stats[-1]['max_disp']:.1f}px")

    mesh.close()
    if not rows:
        sys.exit("no faces aligned (check --pose3d / yaw range / input folder)")
    grid = np.vstack(rows)
    out_png = os.path.join(args.out, "preview_flatjaw.png")
    cv2.imwrite(out_png, grid)
    import json
    with open(os.path.join(args.out, "preview_flatjaw_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), n=len(stats),
                       jacobian_min=min(s["jacobian_min"] for s in stats),
                       jacobian_min_mean=float(np.mean([s["jacobian_min"] for s in stats])),
                       samples=stats), f, indent=2)
    print(f"wrote {out_png}  n={len(stats)}  min Jacobian={min(s['jacobian_min'] for s in stats):.3f}")


if __name__ == "__main__":
    main()
