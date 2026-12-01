#!/usr/bin/env python3
"""Automatic checks on a generated dataset:
 1. Jacobian / inverse-flow statistics from meta.json
 2. flow consistency: warping x with the saved flow should recover y (PSNR vs |x-y|)
 3. analytic landmarks of x vs. landmarks re-detected on x by MediaPipe
 4. sharpness (Laplacian variance in the face region) of x vs y -> is blur a cue?
  python sanity_check.py DATASET [--n 40]
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

from fdlib import distortions as D
from fdlib.landmarks import FaceMesh


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse < 1e-9 else 10 * np.log10(255 ** 2 / mse)


def lapvar(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F)[mask].var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    ds = a.dataset
    rows = [r for r in csv.DictReader(open(os.path.join(ds, "manifest.csv"), encoding="utf-8"))]
    dist = [r for r in rows if r["kind"] == "distort"]
    idn = [r for r in rows if r["kind"] == "identity"]
    metas = [json.load(open(os.path.join(ds, r["meta_path"]), encoding="utf-8")) for r in dist]
    print(f"{len(rows)} pairs ({len(dist)} distorted, {len(idn)} identity)")
    print("min Jacobian det: min %.3f  mean %.3f | field_scale<1 in %d/%d samples | inverse residual max %.4f px" % (
        min(m["jacobian_min"] for m in metas), np.mean([m["jacobian_min"] for m in metas]),
        sum(m["field_scale"] < 1 for m in metas), len(metas), max(m["inverse_residual_px"] for m in metas)))
    print("mean #active distortions %.2f | max displacement px: mean %.2f  max %.2f" % (
        np.mean([len(m["params"]["active"]) for m in metas]), np.mean([m["max_disp_px"] for m in metas]),
        max(m["max_disp_px"] for m in metas)))

    mesh = FaceMesh()
    rng = np.random.default_rng(0)
    sel = rng.choice(len(dist), min(a.n, len(dist)), replace=False)
    ps_id, ps_fl, e_an, e_y, sh_x, sh_y, sh_cnt = [], [], [], [], [], [], []
    for i in sel:
        r, m = dist[i], metas[i]
        x = cv2.imread(os.path.join(ds, r["x_path"]))
        y = cv2.imread(os.path.join(ds, r["y_path"]))
        size = x.shape[0]
        lm_y, lm_x = np.array(m["landmarks_y"]), np.array(m["landmarks_x"])
        # sharpness inside face mask
        mask = D.face_mask(lm_y, size, size) > 0.9
        sh_x.append(lapvar(x, mask)); sh_y.append(lapvar(y, mask))
        # flow consistency
        if r["flow_path"]:
            fl = np.load(os.path.join(ds, r["flow_path"])).astype(np.float32)
            fl = cv2.resize(fl, (size, size), interpolation=cv2.INTER_CUBIC)
            xs = np.arange(size, dtype=np.float32)
            rec = cv2.remap(x, xs[None, :] + fl[..., 0], xs[:, None] + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            ps_id.append(psnr(x, y)); ps_fl.append(psnr(rec, y))
        # landmarks re-detected on x
        faces = mesh.detect(x)
        if len(faces) == 1:
            det = faces[0]
            fw = abs(lm_y[454, 0] - lm_y[234, 0])
            e_an.append(np.linalg.norm(det - lm_x, axis=1).mean() / fw * 100)
            e_y.append(np.linalg.norm(det - lm_y, axis=1).mean() / fw * 100)
    mesh.close()
    if ps_id:
        print("flow check  PSNR(x,y) %.2f dB  ->  PSNR(warp(x,flow),y) %.2f dB" % (np.mean(ps_id), np.mean(ps_fl)))
    print("landmarks re-detected on x vs analytic lm_x: %.3f%% of face width | vs (unmoved) lm_y: %.3f%%  (n=%d)" % (
        np.mean(e_an), np.mean(e_y), len(e_an)))
    print("face-region Laplacian variance: x %.1f  y %.1f  (ratio x/y %.3f)" % (np.mean(sh_x), np.mean(sh_y), np.mean(sh_x) / np.mean(sh_y)))


if __name__ == "__main__":
    main()
