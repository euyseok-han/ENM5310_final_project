#!/usr/bin/env python3
"""Preview update12 axes (forehead, width+feature follow, morph, flat jaw).

--force-max sets each forced axis to its true dataset maximum (same formula as
sample_params: natural severity high end, strength_clip 2.0, heavy tail, ramps,
WIDTH_AMT_MAX / FLAT_JAW_AMT_MAX). Without --force-max, --isolate uses a mid-range
amount (sigma * 0.30 * 1.15 * --force-strength) that is below the dataset max.
--force-strength 1.9 is a visual reference, not the sampler max.

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_width_max --force-axis width --isolate --width-sign both --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_forehead --force-axis forehead --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_features --force-axis features --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_flat_jawline --force-axis flat_jawline --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_morph --force-axis morph --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_chin --force-axis chin --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_nose --force-axis nose --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_eyes --force-axis eyes --isolate --force-max --limit 12 --gender female

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v83_mouth --force-axis mouth --isolate --force-max --limit 12 --gender female

  # v8.4: random dataset samples (natural: each axis on with its own p, realism clip 2.75, severity tier)
  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_8k --out preview_v84_natural --with-natural --limit 16 --gender female --seed 1

  python face_distort\\preview_u12.py --input dataset\\gt_faces\\celeb_female_yaw --out preview_v83_yaw_nat --with-natural --realism-clip 2.75 --pose3d --min-yaw-deg 20 --max-yaw-deg 45 --max-pad 0.35 --limit 12 --gender female

Columns: GT | distorted | overlay (green = GT, red = warped).
--force-axis may be repeated or comma-separated. Aliases:
  forehead, width, features, morph, flat_jawline, chin, nose, eyes, mouth,
  or any named axis in the spec.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from fdlib import distortions as D
from fdlib.landmarks import GROUPS, IDX, FaceMesh, ensure_model, forehead_points
from fdlib.pipeline import INTERP, build_field_3d, load_and_align
from generate_dataset import list_images
from make_preview import label

ALIASES = {
    "forehead": ["forehead_height", "forehead_width"],
    "width": ["face_width"],
    "features": ["eye_width", "eye_distance", "nostril_width", "mouth_width"],
    "morph": ["region_morph"],
    "flatjaw": ["flat_jawline"],
    "flat_jaw": ["flat_jawline"],
    "flat_jawline": ["flat_jawline"],
    "chin": ["chin_length", "chin_tip_length", "chin_protrusion", "chin_width", "chin_shift"],
    "nose": ["nostril_width", "nose_length", "nose_tip_width", "nose_bridge_width",
             "nose_vertical", "nose_deviate", "nose_axis_tilt", "nose_ala_asym"],
    "eyes": ["eye_width", "eye_opening", "eye_tilt", "eye_tilt_asym", "eye_distance",
             "eye_vertical", "eye_asym_shift", "eye_asym_scale", "eye_asym_opening"],
    "eye": ["eye_width", "eye_opening", "eye_tilt", "eye_tilt_asym", "eye_distance",
            "eye_vertical", "eye_asym_shift", "eye_asym_scale", "eye_asym_opening"],
    "mouth": ["mouth_width", "lips_thin", "upper_lip_thin", "lower_lip_thin",
              "mouth_corner_droop", "mouth_corner_asym", "mouth_tilt", "mouth_shift",
              "upper_lip_asym", "mouth_vertical"],
}


def _pt(p):
    return tuple(np.round(p).astype(int))


def _resolve_axes(names):
    out = []
    for raw in names:
        for part in str(raw).split(","):
            k = part.strip()
            if not k:
                continue
            out.extend(ALIASES.get(k, [k]))
    # unique, stable
    seen, uniq = set(), []
    for k in out:
        if k not in seen:
            seen.add(k)
            uniq.append(k)
    return uniq


def overlay(y_img, d, lm, size):
    vis = y_img.copy()
    lm_x = lm + D.sample_field(d, lm, size)
    G = 16
    xs = np.linspace(0, size - 1, G)
    ys = np.linspace(int(0.08 * size), size - 1, 14)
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

    def _poly(ids, a, b, w=2):
        for i, j in zip(ids, ids[1:]):
            cv2.line(vis, _pt(a[i]), _pt(a[j]), (60, 200, 60), w, cv2.LINE_AA)
            cv2.line(vis, _pt(b[i]), _pt(b[j]), (40, 40, 230), w, cv2.LINE_AA)

    def _poly_xy(pts_a, pts_b, w=2):
        for i in range(len(pts_a) - 1):
            cv2.line(vis, _pt(pts_a[i]), _pt(pts_a[i + 1]), (60, 200, 60), w, cv2.LINE_AA)
            cv2.line(vis, _pt(pts_b[i]), _pt(pts_b[i + 1]), (40, 40, 230), w, cv2.LINE_AA)

    _poly(GROUPS["jawline"], lm, lm_x, 2)
    # forehead / hairline band
    Ha = forehead_points(lm, 0.5)
    Hx = forehead_points(lm_x, 0.5)
    if len(Ha) >= 2:
        order = np.argsort(Ha[:, 0])
        _poly_xy(Ha[order], Hx[order], 2)
    # features
    for side in ("right", "left"):
        _poly(list(GROUPS[f"{side}_eye"]), lm, lm_x, 1)
    if "right_ala" in GROUPS:
        _poly(list(GROUPS["right_ala"]) + list(GROUPS["left_ala"][:1]), lm, lm_x, 1)
    mouth_ids = list(dict.fromkeys(list(GROUPS.get("upper_lip", []))[:6] + [IDX["MOUTH_R"], IDX["MOUTH_L"]]))
    if len(mouth_ids) >= 2:
        _poly(mouth_ids, lm, lm_x, 1)
    return vis


def _signed_mid_amt(spec, key, sigma_scale, sev, strength):
    """Isolate mid-range amt (no tail / ramps), signed in the axis mode's ugly direction, then capped."""
    sig = float((spec.get(key) or {}).get("sigma", 0.04))
    mag = abs(sig * float(sigma_scale) * float(sev) * 1.15 * float(strength))
    mode = (spec.get(key) or {}).get("mode", "signed")
    val = -mag if mode == "neg" else mag
    if key == "flat_jawline":
        val = float(np.clip(val, 0.0, float(D.FLAT_JAW_AMT_MAX)))
    if key == "nose_deviate":
        val = float(np.clip(val, -float(D.NOSE_DEVIATE_AMT_MAX), float(D.NOSE_DEVIATE_AMT_MAX)))
    return round(val, 5)


def force_params(spec, axes, isolate, rng, gender, sigma_scale, severity, strength, morph_scale,
                 width_sign="+", width_asym=None, width_asym_side="left", force_max=False):
    sev = 1.0 if isolate else D.parse_severity(severity)(rng)
    fw_lo, fw_hi = D.face_width_sample_limits(spec, sigma_scale=sigma_scale)

    fs = dict(D.UPDATE3_LOCKS)
    def _assign_axis(P, k):
        if force_max:
            P[k] = D.axis_force_max_amt(k, spec, sigma_scale=sigma_scale, sign=width_sign, force_sign=fs)
        else:
            P[k] = _signed_mid_amt(spec, k, sigma_scale, sev, strength)

    if isolate:
        P = {k: 0.0 for k in spec}
        # v8.3b: random left/right per image (dataset does the same in sample_params)
        for sk in ("eye_asym_side", "eye_tilt_side", "face_asym_side", "nose_deviate_side",
                   "nose_ala_side", "brow_asym_side", "mouth_asym_side", "chin_shift_side"):
            P[sk] = "right" if rng.random() < 0.5 else "left"
        P["active"] = [k for k in axes if k != "region_morph"]
        P["severity"] = 1.0
        P["gender"] = gender or ""
        P["sample_all"] = False
        P["morph_scale"] = 0.0 if "region_morph" not in axes else float(morph_scale)
        for k in axes:
            if k == "region_morph":
                continue
            if k not in spec:
                raise SystemExit(f"unknown axis {k}")
            _assign_axis(P, k)
        if "face_width" in axes:
            P["width_follow"] = 0.60
            if force_max:
                P["face_width"] = fw_lo if width_sign == "-" else fw_hi
            elif width_sign == "-":
                P["face_width"] = -abs(float(P.get("face_width") or 0.0))
            else:
                P["face_width"] = abs(float(P.get("face_width") or 0.0))
            if width_asym:   # v8: tier name "mild" | "strong" | "extreme"
                lo, hi = D.WIDTH_ASYM_WEAK_MUL[width_asym]
                weak = 0.5 * (lo + hi)
                P["width_asym_tier"] = width_asym
                P["width_asym_weak_mul"] = weak
                P["width_asym"] = 1.0 - weak
                P["width_asym_side"] = width_asym_side or "left"
                # --force-max: use the dataset asym cap (slightly below the 1.9 / 0.11 preview)
                floor = D.WIDTH_ASYM_AMT_MAX if force_max else D.WIDTH_ASYM_PREVIEW_FLOOR
                P["face_width"] = float(np.sign(P["face_width"]) or 1.0) * max(abs(P["face_width"]), floor)
                if force_max:
                    P["face_width"] = float(np.sign(P["face_width"]) or 1.0) * D.WIDTH_ASYM_AMT_MAX
        if "region_morph" in axes:
            if force_max:
                # dataset maximum: z=clip on every trait, corrected scale (strength does not apply)
                P["morph_deltas"] = D.morph_deltas_at_max(morph_scale=float(morph_scale))
            else:
                # occupancy matches the dataset (0.35); effective scale includes --force-strength
                P["morph_deltas"] = D.sample_dataset_morph(
                    rng, morph_scale=float(morph_scale) * float(strength))
            if "region_morph" not in P["active"]:
                P["active"] = list(P["active"]) + ["region_morph"]
        if "flat_jawline" in axes:
            P["flat_jawline"] = round(float(np.clip(P.get("flat_jawline") or 0.0,
                                                    0.0, float(D.FLAT_JAW_AMT_MAX))), 5)
            D._damp_competing_flat_jawline(P)
        return P

    P = D.sample_params(
        rng, spec, sev, 1.0, gender=gender or "",
        sample_all=True, sigma_scale=float(sigma_scale), strength_clip=2.0,
        reverse_frac=0.0, force_sign=dict(D.UPDATE3_LOCKS),
        morph_scale=float(morph_scale),
    )
    for k in axes:
        if k == "region_morph":
            if force_max:
                P["morph_deltas"] = D.morph_deltas_at_max(morph_scale=float(morph_scale))
            elif not P.get("morph_deltas"):
                P["morph_deltas"] = D.sample_dataset_morph(rng, morph_scale=float(morph_scale))
            if "region_morph" not in (P.get("active") or []):
                P["active"] = list(P.get("active") or []) + ["region_morph"]
            continue
        _assign_axis(P, k)
        if k not in (P.get("active") or []):
            P["active"] = list(P.get("active") or []) + [k]
    if "face_width" in axes:
        if not P.get("width_follow"):
            P["width_follow"] = 0.60
        if force_max:
            P["face_width"] = fw_lo if width_sign == "-" else fw_hi
        elif width_sign == "-":
            P["face_width"] = -abs(float(P.get("face_width") or 0.0))
        elif width_sign == "+":
            P["face_width"] = abs(float(P.get("face_width") or 0.0))
    if "flat_jawline" in axes:
        P["flat_jawline"] = round(float(np.clip(P.get("flat_jawline") or 0.0,
                                                0.0, float(D.FLAT_JAW_AMT_MAX))), 5)
        D._damp_competing_flat_jawline(P)
    return P


def build_d(al, P, cfg, pose3d, tier_scale=1.0):
    size, G = cfg["size"], cfg["grid"]
    n_sigma = float(cfg.get("realism_clip") or 0)
    if pose3d:
        d, rscale, rinfo, _ = build_field_3d(al, P, cfg)
    else:
        d, rscale, rinfo = D.build_and_clip_grouped(
            D.face_geometry(al["lm_y"]), P, al["lm_y"], size, G, cfg["fh_factor"],
            n_sigma, prior=cfg.get("clip_prior"))
    if tier_scale != 1.0:      # dataset: severity tier scales the already-clipped field
        d = (d * float(tier_scale)).astype(np.float32)
    dfield, fscale, jmin = D.scale_field_to_jac(d, size, min_jac=float(cfg["min_jac"]))
    return dfield, rscale, fscale, jmin


def render(al, d, cfg):
    u, resid = D.invert_flow(d, cfg["size"])
    x = D.apply_pull_map(al["crop_ws"], u, cfg["size"], cfg["supersample"], INTERP[cfg["interp"]])
    return x, resid


def _tag(P, axes, jmin, yaw):
    bits = []
    for k in axes:
        if k == "region_morph":
            n = len(P.get("morph_deltas") or {})
            bits.append(f"morph={n}")
        else:
            bits.append(f"{k.split('_')[0]}={float(P.get(k) or 0):.3f}")
    if P.get("width_follow"):
        bits.append(f"fol={float(P['width_follow']):.2f}")
    bits.append(f"J={jmin:.2f}")
    bits.append(f"yaw={yaw:.0f}")
    return " ".join(bits)[:80]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--thumb", type=int, default=260)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="female")
    ap.add_argument("--force-axis", action="append", default=[],
                    help="axis or alias (forehead/width/features/morph/flat_jawline/"
                         "chin/nose/eyes/mouth). Repeatable.")
    ap.add_argument("--force-strength", type=float, default=1.0,
                    help="multiplier on the isolated / forced mid-range amount "
                         "(amt = sigma * sigma_scale * 1.15 * strength, no tail/ramps). "
                         "Does not reach the dataset maximum. v8.2/v8.3 width cap is "
                         "~1.15x --force-strength 1.9. Use --force-max for the real max.")
    ap.add_argument("--force-max", action="store_true",
                    help="v8.3: set each forced axis to the exact largest value sample_params "
                         "can produce (natural severity high end, strength_clip 2.0, heavy "
                         "tail, ramps, WIDTH_AMT_MAX / FLAT_JAW_AMT_MAX). Overrides "
                         "--force-strength. flat_jawline shows 0.03618. Morph uses z=clip on "
                         "every trait at DEFAULT_MORPH_SCALE * --morph-scale. With "
                         "--force-width-asym, uses WIDTH_ASYM_AMT_MAX.")
    ap.add_argument("--width-sign", choices=["+", "-", "both"], default="both",
                    help="for --force-axis width: widen (+), narrow (-), or alternate both")
    ap.add_argument("--force-width-asym", action="store_true",
                    help="force a visible left/right width imbalance on --force-axis width")
    ap.add_argument("--width-asym-tier", choices=["mild", "strong", "extreme"], default="strong",
                    help="v8: which asym tier --force-width-asym uses")
    ap.add_argument("--width-asym-side", choices=["left", "right", "both"], default="both")
    ap.add_argument("--isolate", action="store_true", default=True)
    ap.add_argument("--with-natural", dest="isolate", action="store_false")
    ap.add_argument("--sigma-scale", type=float, default=0.30)
    ap.add_argument("--severity", default="natural")
    ap.add_argument("--realism-clip", type=float, default=None,
                    help="default: 2.75 for random dataset samples (no --force-axis, like generate_dataset "
                         "--severity natural), 0 (off) for forced-axis previews")
    ap.add_argument("--tier", choices=["random", "almost", "slight", "strong"], default="random",
                    help="random dataset samples: force one severity tier (strong = full-strength field, "
                         "the worst case of the dataset). Default random = dataset tier mix.")
    ap.add_argument("--no-tiers", action="store_true",
                    help="random dataset samples: skip the almost/slight/strong severity tier (default: tiers on, as in the dataset)")
    ap.add_argument("--forehead-scale", type=float, default=1.0)
    ap.add_argument("--width-scale", type=float, default=1.0)
    ap.add_argument("--morph-scale", type=float, default=1.0)
    ap.add_argument("--flatjaw-prob", type=float, default=0.28)
    ap.add_argument("--flatjaw-strength", type=float, default=1.0)
    ap.add_argument("--min-jac", type=float, default=0.5)
    ap.add_argument("--pose3d", action="store_true")
    ap.add_argument("--far-side-mode", choices=["v84", "foreshorten"], default="foreshorten",
                    help="with --pose3d (v8.4y): far-half warp, see generate_dataset.py")
    ap.add_argument("--no-far-damp", action="store_true", help="with --pose3d: disable far-side damping (ablation)")
    ap.add_argument("--min-yaw-deg", type=float, default=0.0)
    ap.add_argument("--max-yaw-deg", type=float, default=45.0)
    ap.add_argument("--max-pad", type=float, default=0.35)
    ap.add_argument("--model", default=None)
    ap.add_argument("--name", default="", help="output filename stem (default from axes)")
    args = ap.parse_args()

    axes = _resolve_axes(args.force_axis)
    if not axes and args.isolate:
        # natural-only is allowed with --with-natural and no --force-axis
        pass

    os.makedirs(args.out, exist_ok=True)
    imgs = list_images(args.input)
    if not imgs:
        sys.exit(f"no images in {args.input}")

    if args.realism_clip is None:
        args.realism_clip = 2.75 if (not axes and args.severity == "natural") else 0.0
    spec = D.spec_for_preset(args.severity, D.DEFAULT_SPEC)
    if args.gender in ("male", "female"):
        spec = D.spec_for_gender(args.gender, spec)
    spec = D.apply_flatjaw_overrides(spec, prob=args.flatjaw_prob, strength=args.flatjaw_strength)
    spec = D.apply_wh_overrides(spec, forehead_scale=args.forehead_scale, width_scale=args.width_scale)

    size = args.size
    cfg = dict(size=size, supersample=2, grid=size // 2, eye_dist=0.25, eye_y=0.40,
               max_yaw=1.0 if args.pose3d else 0.30, max_pad=args.max_pad,
               fh_factor=0.5, interp="lanczos4", min_jac=args.min_jac,
               realism_clip=args.realism_clip, pose3d=bool(args.pose3d),
               min_yaw_deg=args.min_yaw_deg, max_yaw_deg=args.max_yaw_deg,
               no_far_damp=bool(args.no_far_damp), far_side_mode=args.far_side_mode, clip_prior=None, morph_scale=args.morph_scale)
    if args.realism_clip and args.realism_clip > 0:
        g = args.gender if args.gender in ("male", "female") else ""
        cfg["clip_prior"] = D.load_real_prior(gender=g)

    model = ensure_model(args.model)
    mesh = FaceMesh(model, with_pose=bool(args.pose3d))
    T = args.thumb
    rows, stats = [], []
    kept = 0
    stem = args.name or ("_".join(args.force_axis).replace(",", "_") if args.force_axis else "natural")
    stem = stem.replace(" ", "") or "natural"

    if "face_width" in axes or (not axes):
        fw_lo, fw_hi = D.face_width_sample_limits(spec, sigma_scale=args.sigma_scale)
        a19 = D.isolate_face_width_amt(sigma_scale=args.sigma_scale, strength=1.9, spec=spec)
        a_str = D.isolate_face_width_amt(sigma_scale=args.sigma_scale, strength=args.force_strength, spec=spec)
        print(f"dataset face_width limits: narrow={fw_lo:.5f}  widen={fw_hi:.5f}  "
              f"(cap WIDTH_AMT_MAX={D.WIDTH_AMT_MAX}, asym cap={D.WIDTH_ASYM_AMT_MAX})")
        print(f"--force-strength {args.force_strength:g} (isolate, no tail/ramps) => amt={a_str:.5f}")
        print(f"--force-strength 1.9 => amt={a19:.5f}; dataset widen max is {100*fw_hi/a19:.1f}% of that. "
              f"Use --force-max to preview the real dataset maximum.")

    if axes:
        mode = "FORCE-MAX (dataset maximum)" if args.force_max else (
            "isolate mid-range (not dataset max)" if args.isolate else "forced mid-range on a natural mix")
        print(f"forced amts [{mode}]:")
        for k in axes:
            if k == "region_morph":
                eff = D.effective_morph_scale(args.morph_scale)
                if args.force_max:
                    md = D.morph_deltas_at_max(morph_scale=args.morph_scale)
                    print(f"  region_morph  effective_scale={eff:.4f}  z=clip all traits:")
                    for t, v in md.items():
                        print(f"    {t}={v:.5f}")
                else:
                    used_scale = eff * (float(args.force_strength) if args.isolate else 1.0)
                    print(f"  region_morph  random occupancy=0.35  effective_scale={used_scale:.4f}  "
                          f"(not force-max; traits/signs vary per image)")
                continue
            lo, hi = D.axis_sample_max(k, spec, sigma_scale=args.sigma_scale, force_sign=dict(D.UPDATE3_LOCKS))
            if args.force_max:
                used = D.axis_force_max_amt(k, spec, sigma_scale=args.sigma_scale, sign="+",
                                            force_sign=dict(D.UPDATE3_LOCKS))
                # width sign is per-image when "both"; print both endpoints
                if k == "face_width" and args.width_sign == "both":
                    print(f"  {k}  dataset (lo,hi)=({lo:.5f},{hi:.5f})  using=alternate {lo:.5f}/{hi:.5f}")
                elif k == "face_width":
                    used = lo if args.width_sign == "-" else hi
                    print(f"  {k}  dataset (lo,hi)=({lo:.5f},{hi:.5f})  using={used:.5f}")
                else:
                    print(f"  {k}  dataset (lo,hi)=({lo:.5f},{hi:.5f})  using={used:.5f}")
            else:
                used = _signed_mid_amt(spec, k, args.sigma_scale, 1.0 if args.isolate else 1.0, args.force_strength)
                print(f"  {k}  dataset (lo,hi)=({lo:.5f},{hi:.5f})  mid-range using={used:.5f}")
        if args.force_max:
            print("using --force-max.")

    for i, path in enumerate(imgs):
        if kept >= args.limit:
            break
        al = load_and_align(path, cfg, mesh)
        if isinstance(al, str):
            continue
        yaw = float(al.get("yaw_deg") or 0.0)
        rng = np.random.default_rng([args.seed, i, 12])
        if axes:
            wsign = args.width_sign
            if wsign == "both" and "face_width" in axes:
                wsign = "+" if (kept % 2 == 0) else "-"
            asym = args.width_asym_tier if args.force_width_asym else None
            aside = args.width_asym_side
            if aside == "both":
                aside = "left" if (kept % 2 == 0) else "right"
            P = force_params(spec, axes, args.isolate, rng,
                             args.gender if args.gender != "all" else "",
                             args.sigma_scale, args.severity, args.force_strength, args.morph_scale,
                             width_sign=wsign, width_asym=asym, width_asym_side=aside,
                             force_max=bool(args.force_max))
        else:
            # random dataset sample: same call as fdlib/pipeline.py (v8.4: each axis is on with its own p)
            sev = D.parse_severity(args.severity)(rng)
            P = D.sample_params(rng, spec, sev, 1.0,
                                gender=args.gender if args.gender != "all" else "",
                                sample_all=True, sigma_scale=args.sigma_scale,
                                force_sign=dict(D.UPDATE3_LOCKS),
                                morph_scale=args.morph_scale)
            tname, tscale = "-", 1.0
            if args.severity == "natural" and not args.no_tiers:
                probs = None if args.tier == "random" else [1.0 if t == args.tier else 0.0 for t in D.TIER_NAMES]
                tname, tscale = D.sample_severity_tier(rng, probs)
            P["severity_tier"], P["tier_scale"] = tname, round(float(tscale), 4)
        d, rscale, fscale, jmin = build_d(al, P, cfg, args.pose3d,
                                          tier_scale=float(P.get("tier_scale", 1.0)) if not axes else 1.0)
        x, resid = render(al, d, cfg)
        y = al["crop"]
        ov = overlay(y, d, al["lm_y"], size)
        if axes:
            tag = _tag(P, axes, jmin, yaw)
        else:   # random dataset sample: tier + how many axes are on + the v8.4-tuned ones
            act = [k for k in (P.get("active") or []) if k != "region_morph"]
            tag = (f"{P.get('severity_tier')} n={len(act)} nW={float(P.get('nostril_width') or 0):.2f} "
                   f"dev={float(P.get('nose_deviate') or 0):.2f} mid={float(P.get('midface_length') or 0):.2f} "
                   f"chin={float(P.get('chin_length') or 0):.2f} fw={float(P.get('face_width') or 0):.2f}")
        name = Path(path).stem[:28]
        row = np.hstack([
            label(cv2.resize(y, (T, T)), f"GT {name}", 0.38),
            label(cv2.resize(x, (T, T)), tag, 0.30),
            label(cv2.resize(ov, (T, T)), "green=GT  red=x", 0.36),
        ])
        rows.append(row)
        stats.append(dict(path=path, yaw=yaw, jacobian_min=jmin, realism_scale=float(rscale),
                          jac_scale=float(fscale), residual=float(resid),
                          max_disp=float(np.linalg.norm(d, axis=-1).max()),
                          width_follow=float(P.get("width_follow") or 0),
                          morph_n=len(P.get("morph_deltas") or {}),
                          n_active=len([k for k in (P.get("active") or []) if k != "region_morph"]),
                          severity_tier=P.get("severity_tier"),
                          active=list(P.get("active") or []),
                          params={k: float(P[k]) for k in axes if k != "region_morph" and k in P},
                          morph_deltas={t: float(v) for t, v in (P.get("morph_deltas") or {}).items()}))
        kept += 1
        print(f"{name:28s} yaw={yaw:6.1f} {tag} max|d|={stats[-1]['max_disp']:.1f}px")

    mesh.close()
    if not rows:
        sys.exit("no faces aligned (check --pose3d / yaw range / input folder)")
    grid = np.vstack(rows)
    out_png = os.path.join(args.out, f"preview_{stem}.png")
    cv2.imwrite(out_png, grid)
    # also a compact top strip
    top = min(4, len(rows))
    cv2.imwrite(os.path.join(args.out, f"preview_{stem}_top{top}.png"), np.vstack(rows[:top]))
    with open(os.path.join(args.out, f"preview_{stem}_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), axes=axes, n=len(stats),
                       jacobian_min=min(s["jacobian_min"] for s in stats),
                       jacobian_min_mean=float(np.mean([s["jacobian_min"] for s in stats])),
                       samples=stats), f, indent=2)
    print(f"wrote {out_png}  n={len(stats)}  min Jacobian={min(s['jacobian_min'] for s in stats):.3f}")


if __name__ == "__main__":
    main()
