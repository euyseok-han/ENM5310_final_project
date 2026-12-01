#!/usr/bin/env python3
"""Make preview images from a generated dataset (or run on raw images for the landmark overlay).

  python make_preview.py --dataset out/ --out-dir . [--rows 4] [--landmarks-from /path/to/images]
Writes preview.png (GT + distorted variants + one identity pair), preview_diff.png (|x-y| x4) and
landmarks.png (landmark groups incl. extrapolated hairline; needs --landmarks-from).
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np

from fdlib import distortions as D
from fdlib.landmarks import GROUPS, FaceMesh, forehead_points, ensure_model

COL = {"right_eye": (255, 128, 0), "left_eye": (255, 128, 0), "right_iris": (255, 0, 255), "left_iris": (255, 0, 255),
       "right_brow": (0, 200, 255), "left_brow": (0, 200, 255), "nose_bridge": (0, 255, 0), "nose_base": (0, 255, 0),
       "right_ala": (0, 0, 255), "left_ala": (0, 0, 255), "lips_outer": (60, 60, 255), "lips_inner": (150, 150, 255),
       "jawline": (255, 255, 0), "chin": (0, 255, 255), "forehead_oval": (0, 140, 255), "cheek": (200, 200, 200)}


def label(img, text, scale=0.5):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_landmarks(img, lm, groups=COL, extra=True, r=2, label_idx=False):
    out = img.copy()
    for gname, col in groups.items():
        for i in GROUPS[gname]:
            cv2.circle(out, tuple(np.round(lm[i]).astype(int)), r, col, -1, cv2.LINE_AA)
    if extra:
        for p in forehead_points(lm, 0.5):
            cv2.circle(out, tuple(np.round(p).astype(int)), 4, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(out, tuple(np.round(p).astype(int)), (0, 255, 255), cv2.MARKER_CROSS, 7, 1)
    return out


def landmarks_image(paths, out_png, size=512, model=None):
    from fdlib.pipeline import load_and_align
    mesh = FaceMesh(model)
    cfg = dict(size=size, supersample=1, eye_dist=0.25, eye_y=0.40, max_yaw=1.0, max_pad=0.5)
    cols = []
    for p in paths:
        al = load_and_align(p, cfg, mesh)
        if isinstance(al, str):
            continue
        im, lm = al["crop"], al["lm_y"]
        raw = label(im, "aligned crop")
        ov = label(draw_landmarks(im, lm, r=2), "groups (yellow +/o = extrapolated hairline)", 0.4)
        allp = im.copy()
        for q in lm:
            cv2.circle(allp, tuple(np.round(q).astype(int)), 1, (0, 255, 0), -1, cv2.LINE_AA)
        allp = label(allp, "all 478 points (468 mesh + 10 iris)")
        cols.append(np.vstack([raw, allp, ov]))
        if len(cols) == 3:
            break
    mesh.close()
    cv2.imwrite(out_png, np.hstack(cols))
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=5, help="distorted variants per row")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--landmarks-from", default=None, help="dir of raw images for landmarks.png")
    ap.add_argument("--model", default=None)
    ap.add_argument("--thumb", type=int, default=256)
    a = ap.parse_args()
    ds = a.dataset
    os.makedirs(a.out_dir, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(ds, "manifest.csv"), encoding="utf-8")))
    by_gt = {}
    for r in rows:
        by_gt.setdefault(r["gt_id"], []).append(r)
    random.seed(a.seed)
    gts = random.sample(sorted(by_gt), min(a.rows, len(by_gt)))
    T = a.thumb

    def rd(p, lm=None):
        im = cv2.imread(os.path.join(ds, p))
        return cv2.resize(im, (T, T), interpolation=cv2.INTER_AREA)

    grid, dgrid, fgrid = [], [], []
    for gt in gts:
        rs = by_gt[gt]
        y = rd(rs[0]["y_path"])
        dist = [r for r in rs if r["kind"] == "distort"][:a.cols]
        ident = [r for r in rs if r["kind"] == "identity"][:1]
        cells = [label(y, f"GT {gt[:14]}")]
        dcells = [label(np.zeros_like(y) + 40, "|x-y| x4")]
        for r in dist + ident:
            x = rd(r["x_path"])
            m = json.load(open(os.path.join(ds, r["meta_path"]), encoding="utf-8"))
            txt = ("identity pair" if r["kind"] == "identity" else f"sev {m['params']['severity']:.2f} {r['active'].replace('|',',')[:44]}")
            cells.append(label(x, txt, 0.36))
            df = np.clip(np.abs(x.astype(np.float32) - y.astype(np.float32)) * 4, 0, 255).astype(np.uint8)
            dcells.append(label(df, "", 0.3))
        while len(cells) < a.cols + 2:
            cells.append(np.zeros_like(y)); dcells.append(np.zeros_like(y))
        grid.append(np.hstack(cells)); dgrid.append(np.hstack(dcells))
    cv2.imwrite(os.path.join(a.out_dir, "preview.png"), np.vstack(grid))
    cv2.imwrite(os.path.join(a.out_dir, "preview_diff.png"), np.vstack(dgrid))
    if a.landmarks_from:
        from generate_dataset import list_images
        landmarks_image(list_images(a.landmarks_from), os.path.join(a.out_dir, "landmarks.png"), model=a.model)
    print("wrote previews to", a.out_dir)


if __name__ == "__main__":
    main()
