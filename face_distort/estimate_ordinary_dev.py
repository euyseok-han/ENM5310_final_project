#!/usr/bin/env python3
"""Estimate the 'ordinary vs celebrity' landmark direction for ordinary_dev.

The trained model restores *synthetic* distortions well, but ordinary unattractive
faces often lie outside that distribution. This script measures the mean landmark
difference between less-attractive and attractive faces *in the same aligned crop*
the generator uses, plus a few PCA modes of residual variation.

  # CelebA / CelebAMask-HQ with the Attractive attribute:
  python estimate_ordinary_dev.py --input CelebAMask-HQ/CelebA-HQ-img \\
      --attr-file CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt --gender female \\
      --out face_distort/fdlib/ordinary_dev_prior.json -n 800

  # Two folders of already-selected images:
  python estimate_ordinary_dev.py --attractive-dir celeb_female_2k --ordinary-dir ordinary_female \\
      --gender female --out face_distort/fdlib/ordinary_dev_prior.json

Put the JSON next to fdlib/distortions.py (ordinary_dev_prior.json) and the
generator will mix this data-driven field into `ordinary_dev`. If the file is
missing, a hand-designed correlated bundle is used instead.

`--attr-file` uses Attractive=+1 as the celebrity-like group and Attractive=-1
as the ordinary / less-attractive group. `--gender` filters on the Male column.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm

from fdlib.attributes import find_attr_file, gender_of, load_attr_file, lookup
from fdlib.directions import (
    compare_feature_groups, format_direction_table, modes_from_comparison, shape_features,
)
from fdlib.distortions import face_geometry
from fdlib.landmarks import FaceMesh, ensure_model
from fdlib.pipeline import load_and_align


def list_images(root):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    out = []
    for dp, _, fns in os.walk(root, followlinks=True):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in exts:
                out.append(os.path.join(dp, fn))
    return sorted(out)


def collect(paths, mesh, cfg, limit):
    lms, fws, skipped = [], [], 0
    for p in tqdm(paths[:limit] if limit else paths, desc="align", unit="img"):
        al = load_and_align(p, cfg, mesh)
        if isinstance(al, str):
            skipped += 1
            continue
        lms.append(al["lm_y"].astype(np.float64))
        # ear-to-ear
        lms_i = al["lm_y"]
        fws.append(float(abs(lms_i[234, 0] - lms_i[454, 0])))
    return np.stack(lms) if lms else None, (float(np.mean(fws)) if fws else None), skipped


def pca_modes(residuals, k=3):
    """residuals: (N, P, 2) -> list of {scale, dxy} with unit dxy and scale=std of that mode."""
    n, p, _ = residuals.shape
    X = residuals.reshape(n, -1)
    X = X - X.mean(0, keepdims=True)
    # economy SVD
    try:
        _, s, vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return []
    modes = []
    for i in range(min(k, vt.shape[0])):
        dxy = vt[i].reshape(p, 2)
        nrm = float(np.linalg.norm(dxy)) + 1e-8
        dxy = dxy / nrm
        # scale so z=1 is one std of the coefficient: coeff std = s[i] / sqrt(n-1)
        scale = float(s[i] / max(np.sqrt(max(n - 1, 1)), 1.0))
        modes.append({"scale": scale, "dxy": dxy.tolist()})
    return modes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="image folder (use with --attr-file)")
    ap.add_argument("--attr-file", default=None)
    ap.add_argument("--attractive-dir", default=None, help="folder of attractive / celebrity-like faces")
    ap.add_argument("--ordinary-dir", default=None, help="folder of ordinary / less-attractive faces")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "fdlib", "ordinary_dev_prior.json"))
    ap.add_argument("--direction-out", default=None,
                    help="where to write direction_prior_{gender}.json "
                         "(default: fdlib/direction_prior_{gender}.json next to this script)")
    ap.add_argument("--celeb-dir", default=None,
                    help="optional celebrity GT folder; compared against Attractive=-1 / ordinary")
    ap.add_argument("--d-threshold", type=float, default=0.1,
                    help="|Cohen's d| below this → two-sided (signed) mode")
    ap.add_argument("--min-group", type=int, default=20,
                    help="minimum aligned faces per group (use a smaller value only for smoke tests)")
    ap.add_argument("--force-ala-widen", action="store_true",
                    help="if set, flip ordinary_dev prior components that would narrow the alae")
    ap.add_argument("--print-json", default=None,
                    help="print a previously written direction_prior JSON and exit (no images needed)")
    ap.add_argument("-n", type=int, default=800, help="max images per group")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.print_json:
        rec = json.load(open(a.print_json, encoding="utf-8"))
        print(format_direction_table(rec))
        return

    cfg = dict(size=a.size, supersample=2, eye_dist=0.25, eye_y=0.40, max_yaw=0.45, max_pad=0.2)
    mesh = FaceMesh(ensure_model())

    if a.attractive_dir and a.ordinary_dir:
        pos_paths, neg_paths = list_images(a.attractive_dir), list_images(a.ordinary_dir)
    elif a.input:
        paths = list_images(a.input)
        attr_path = find_attr_file(a.attr_file, a.input)
        if not attr_path:
            sys.exit("need --attr-file (or place list_attr_celeba.txt / "
                     "CelebAMask-HQ-attribute-anno.txt next to --input), "
                     "or pass --attractive-dir and --ordinary-dir")
        print("attr file:", attr_path)
        _, table = load_attr_file(attr_path)
        pos_paths, neg_paths = [], []
        for p in paths:
            rec = lookup(table, p)
            if not rec or "Attractive" not in rec:
                continue
            g = gender_of(rec)
            if a.gender in ("male", "female") and g != a.gender:
                continue
            (pos_paths if rec["Attractive"] == 1 else neg_paths).append(p)
        print(f"Attractive=+1: {len(pos_paths)}   Attractive=-1: {len(neg_paths)}")
    else:
        sys.exit("pass --input + --attr-file, or --attractive-dir + --ordinary-dir")

    rng = np.random.default_rng(a.seed)
    if len(pos_paths) > a.n:
        pos_paths = list(rng.choice(pos_paths, size=a.n, replace=False))
    if len(neg_paths) > a.n:
        neg_paths = list(rng.choice(neg_paths, size=a.n, replace=False))
    if len(pos_paths) < a.min_group or len(neg_paths) < a.min_group:
        mesh.close()
        sys.exit(f"not enough candidates (attractive={len(pos_paths)}, ordinary={len(neg_paths)}; need ≥{a.min_group} each)")

    lm_pos, fw_pos, sk_p = collect(pos_paths, mesh, cfg, None)
    lm_neg, fw_neg, sk_n = collect(neg_paths, mesh, cfg, None)
    if lm_pos is None or lm_neg is None:
        mesh.close()
        sys.exit("alignment produced no landmarks")
    print(f"aligned attractive={len(lm_pos)} (skipped {sk_p})  ordinary={len(lm_neg)} (skipped {sk_n})")

    mean_pos, mean_neg = lm_pos.mean(0), lm_neg.mean(0)
    # displacement that turns an attractive face toward the ordinary mean
    mean_dxy = mean_neg - mean_pos
    from fdlib.distortions import _ala_width, _sanitize_ala_dxy
    w_pos, w_neg = _ala_width(mean_pos), _ala_width(mean_neg)
    print(f"mean alar width: attractive={w_pos:.2f}px  ordinary={w_neg:.2f}px")
    if a.force_ala_widen:
        if w_neg < w_pos:
            print("note: --force-ala-widen: ordinary mean alae were narrower; "
                  "flipping inward ala components in ordinary_dev_prior.")
        mean_dxy = _sanitize_ala_dxy(mean_dxy, mean_pos)
    residuals = lm_neg - mean_pos  # (N, P, 2)
    residuals = residuals - residuals.mean(0, keepdims=True)
    modes = pca_modes(residuals, k=3)
    if a.force_ala_widen:
        for m in modes:
            m["dxy"] = _sanitize_ala_dxy(m["dxy"], mean_pos).tolist()

    rec = dict(size=a.size, fw=fw_pos, n_attractive=int(len(lm_pos)), n_ordinary=int(len(lm_neg)),
               mean_dxy=mean_dxy.tolist(), pca=modes,
               mean_disp_px=float(np.linalg.norm(mean_dxy, axis=-1).mean()),
               max_disp_px=float(np.linalg.norm(mean_dxy, axis=-1).max()))
    gender_key = a.gender if a.gender in ("male", "female") else "all"

    out_path = a.out
    existing = {}
    if os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
    existing[gender_key] = rec
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f)
    print(f"wrote {out_path}  key={gender_key}  mean |d|={rec['mean_disp_px']:.2f}px  "
          f"max |d|={rec['max_disp_px']:.2f}px  pca modes={len(modes)}")

    # ----- per-feature direction prior (Cohen's d) -----
    def _feats(lms):
        return [shape_features(face_geometry(lm)) for lm in lms]

    feats_attr = _feats(lm_pos)
    feats_ord = _feats(lm_neg)
    comp_attr = compare_feature_groups(feats_ord, feats_attr, threshold=a.d_threshold)

    comparisons = {"attractive_vs_ordinary": comp_attr}
    primary = "attractive_vs_ordinary"
    n_celeb = 0
    celeb_paths = list_images(a.celeb_dir) if a.celeb_dir else []
    if celeb_paths:
        if len(celeb_paths) > a.n:
            celeb_paths = list(rng.choice(celeb_paths, size=a.n, replace=False))
        lm_celeb, fw_c, sk_c = collect(celeb_paths, mesh, cfg, None)
        if lm_celeb is None or len(lm_celeb) < max(2, min(a.min_group, 2)):
            print(f"warning: --celeb-dir produced too few alignments (skipped {sk_c}); "
                  "omitting celeb_vs_ordinary comparison")
        else:
            print(f"aligned celeb={len(lm_celeb)} (skipped {sk_c})")
            feats_celeb = _feats(lm_celeb)
            comparisons["celeb_vs_ordinary"] = compare_feature_groups(
                feats_ord, feats_celeb, threshold=a.d_threshold)
            n_celeb = int(len(lm_celeb))
    mesh.close()

    applied = modes_from_comparison(comp_attr)
    direction = dict(
        gender=gender_key,
        d_threshold=float(a.d_threshold),
        n_attractive=int(len(lm_pos)),
        n_ordinary=int(len(lm_neg)),
        n_celeb=n_celeb,
        primary=primary,
        source="Attractive=+1 vs Attractive=-1" if not (a.attractive_dir and a.ordinary_dir)
               else "--attractive-dir vs --ordinary-dir",
        comparisons=comparisons,
        modes=applied,
    )
    d_out = a.direction_out or os.path.join(
        os.path.dirname(__file__), "fdlib", f"direction_prior_{gender_key}.json")
    os.makedirs(os.path.dirname(os.path.abspath(d_out)) or ".", exist_ok=True)
    with open(d_out, "w", encoding="utf-8") as f:
        json.dump(direction, f, indent=2)
    print(f"wrote {d_out}")
    print()
    print(format_direction_table(direction))
    print()
    print("Copy direction_prior_{gender}.json into face_distort/fdlib/ before generating "
          "the dataset so sample_params uses these modes. Hand-coded signs are only a fallback.")



if __name__ == "__main__":
    main()
