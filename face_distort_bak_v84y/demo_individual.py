#!/usr/bin/env python3
"""Show every distortion type alone at +2 sigma (x severity) on one image -> distortions_individual.png.
  python demo_individual.py IMAGE.jpg [--severity 1.0] [--out distortions_individual.png]
"""
import argparse

import cv2
import numpy as np

from fdlib import distortions as D
from fdlib.landmarks import FaceMesh
from fdlib.pipeline import load_and_align
from make_preview import label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--out", default="distortions_individual.png")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--thumb", type=int, default=256)
    ap.add_argument("--zsig", type=float, default=2.0, help="how many sigma to apply")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    a = ap.parse_args()
    mesh = FaceMesh()
    cfg = dict(size=a.size, supersample=2, eye_dist=0.25, eye_y=0.40, max_yaw=1, max_pad=0.5)
    al = load_and_align(a.image, cfg, mesh)
    mesh.close()
    if isinstance(al, str):
        raise SystemExit(f"align failed: {al}")
    lm = al["lm_y"]
    g = D.face_geometry(lm)
    T = a.thumb
    cells = [label(cv2.resize(al["crop"], (T, T), interpolation=cv2.INTER_AREA), "GT (aligned)")]
    spec = D.spec_for_gender(a.gender)
    for name, s in spec.items():
        P = {k: 0.0 for k in spec}
        P["eye_asym_side"] = "left"
        P["eye_tilt_side"] = "left"
        P["face_asym_side"] = "left"
        P["nose_deviate_side"] = "left"
        sign = {"signed": 1, "pos": 1, "neg": -1}[s["mode"]]
        P[name] = sign * a.zsig * s["sigma"] * a.severity
        d = D.build_field(g, P, a.size, a.size // 2)
        jd = float(D.jacobian_det(d, a.size).min())
        u, res = D.invert_flow(d, a.size)
        x = D.apply_pull_map(al["crop_ws"], u, a.size, 2)
        cells.append(label(cv2.resize(x, (T, T), interpolation=cv2.INTER_AREA),
                           f"{name} {P[name]:+.3f} J>{jd:.2f}", 0.36))
        print(f"{name:16s} value {P[name]:+.4f}  min-jac {jd:.3f}  max|d| {np.abs(d).max():.2f}px  inv-resid {res:.4f}px")
    while len(cells) % a.cols:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + a.cols]) for i in range(0, len(cells), a.cols)]
    cv2.imwrite(a.out, np.vstack(rows))


if __name__ == "__main__":
    main()
