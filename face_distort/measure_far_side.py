"""v8.4y: numeric check of far-side vs near-side horizontal warp in yawed faces (--pose3d).

For isolated width axes (face_width / cheek_width / jaw_width / forehead_width) it builds the
canonical field, pulls it back to the image (fdlib.pose3d.pullback_field, mode v84 or foreshorten)
and reports, at the near-side and far-side face contour, the OUTWARD horizontal displacement in px
and relative to that half's image half-width (midline -> contour).  rel_ratio = far_rel / near_rel
(<= 1: far side changes less than the near side, relative to its own size).

  python face_distort\\measure_far_side.py --real fd_yaw_dir  [--synthetic frontal.jpg]
"""
import argparse, os, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from fdlib import distortions as D
from fdlib import pose3d as P3
from fdlib import pipeline as PL
from fdlib.landmarks import FaceMesh

MID = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 17, 18, 200, 199, 175, 152]
PAIRS = {"ear(234/454)": (234, 454), "cheek(93/323)": (93, 323), "jaw(172/397)": (172, 397),
         "forehead(21/251)": (21, 251)}
AXES = {"face_width": 0.036, "cheek_width": 0.028, "jaw_width": 0.038, "forehead_width": 0.038}
COMBO = ("face_width", "cheek_width", "jaw_width")     # summed isolated fields -> region metric


def cfg_for(size=512, mode="foreshorten", damp=True):
    return dict(size=size, supersample=2, grid=size // 2, eye_dist=0.25, eye_y=0.40, max_yaw=1.0,
                max_pad=0.35, fh_factor=0.5, interp="lanczos4", realism_clip=0.0, pose3d=True,
                min_yaw_deg=0.0, max_yaw_deg=90.0, no_far_damp=not damp, clip_prior=None,
                far_side_mode=mode, morph_scale=1.0)


def mid_x(pts, y):
    p = pts[MID]
    a, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return a * y + b


def side_stats(pts, d, size, dcan=None, Lc=None):
    """-> {pair: dict(near_px, far_px, near_hw, far_hw, near_rel, far_rel, rel_ratio, px_ratio)}"""
    out = {}
    for name, (i, j) in PAIRS.items():
        rec = []
        for k in (i, j):
            x, y = float(pts[k, 0]), float(pts[k, 1])
            m = mid_x(pts, y)
            sg = 1.0 if x >= m else -1.0
            dd = D.sample_field(d, np.array([[x, y]]), size)[0]
            cn = (sg * float(D.sample_field(dcan, Lc[[k], :2], size)[0][0])) if dcan is not None else 1.0
            rec.append((abs(x - m), sg * float(dd[0]), cn))
        (hw_a, o_a, c_a), (hw_b, o_b, c_b) = rec
        (nh, no, nc), (fh, fo, fc) = ((hw_a, o_a, c_a), (hw_b, o_b, c_b)) if hw_a >= hw_b else ((hw_b, o_b, c_b), (hw_a, o_a, c_a))
        nrel, frel = no / max(nh, 1e-6), fo / max(fh, 1e-6)
        # canonical-normalised: removes the (random) left/right difference of the frontal field itself
        nn = (frel / fc) / (nrel / nc) if abs(nrel) > 1e-6 and abs(fc) > 1e-6 and abs(nc) > 1e-6 else float("nan")
        out[name] = dict(near_px=no, far_px=fo, near_hw=nh, far_hw=fh, near_rel=nrel, far_rel=frel,
                         rel_ratio=(frel / nrel) if abs(nrel) > 1e-6 else float("nan"), norm_ratio=nn,
                         px_ratio=(fo / no) if abs(no) > 1e-6 else float("nan"))
    return out


def region_ratio(pts, d, size):
    """far/near RELATIVE outward change over the outer half (0.5-1.0 of the half-width) of each half-face,
    cheek->jaw rows. Robust when the far contour landmarks are hidden (>= ~35 deg): far half-width is the
    signed landmark half-width floored at 0.08 * near. Returns (ratio, far_px, near_px, far_hw, near_hw)."""
    mid = pts[MID]
    a, b = np.polyfit(mid[:, 1], mid[:, 0], 1)
    G = d.shape[0]; h = size / G
    gx = (np.arange(G) + 0.5) * h - 0.5
    X, _ = np.meshgrid(gx, gx)
    prs = ((93, 323), (172, 397), (234, 454))
    hl = np.mean([(a * pts[i, 1] + b) - pts[i, 0] for i, j in prs]); hr = np.mean([pts[j, 0] - (a * pts[j, 1] + b) for i, j in prs])
    fs = -1.0 if hl < hr else 1.0
    hf, hn = (hl, hr) if fs < 0 else (hr, hl)
    hf = max(hf, 0.08 * hn)
    rows = (gx >= pts[93, 1]) & (gx <= pts[172, 1])
    s = fs * (X - (a * gx + b)[:, None])
    far = (s > 0.5 * hf) & (s < hf) & rows[:, None]
    near = (-s > 0.5 * hn) & (-s < hn) & rows[:, None]
    of = float((fs * d[..., 0])[far].mean()); on = float((-fs * d[..., 0])[near].mean())
    return ((of / hf) / (on / hn) if abs(on) > 1e-6 else float("nan")), of, on, hf, hn


def field_for(al, key, amt, cfg, mode=None):
    """canonical isolated field -> image field with the chosen far-side mode."""
    size, G = cfg["size"], cfg["grid"]
    fr = al["frame"]
    Lc, _ = P3.canonical_landmarks(al["pts3_y"], fr)
    g = D.face_geometry(Lc)
    P = dict(active=[key]); P[key] = amt
    d_c, _, _ = D.build_and_clip_grouped(g, P, Lc, size, G, cfg["fh_factor"], 0.0)
    dn = P3.depth_and_normals(al["pts3_y"], fr, size, G, Lc)
    return PL.pull_back(d_c, al, dn, cfg, mode or cfg.get("far_side_mode", "v84")), d_c


def combo_field(al, cfg, mode):
    size, G = cfg["size"], cfg["grid"]
    fr = al["frame"]
    Lc, _ = P3.canonical_landmarks(al["pts3_y"], fr)
    g = D.face_geometry(Lc)
    dn = P3.depth_and_normals(al["pts3_y"], fr, size, G, Lc)
    tot = 0
    for k in COMBO:
        P = dict(active=[k]); P[k] = AXES[k]
        d_c, _, _ = D.build_and_clip_grouped(g, P, Lc, size, G, cfg["fh_factor"], 0.0)
        tot = tot + d_c
    return PL.pull_back(np.asarray(tot, np.float32), al, dn, cfg, mode)


def synth_al(al, yaw_deg):
    """Rotate the frontal mesh of `al` about the vertical axis through its centroid (orthographic)."""
    P = np.asarray(al["pts3_y"], float)
    c = P.mean(0)
    P = (P - al["frame"]["c"]) @ al["frame"]["R"].T + al["frame"]["c"]     # de-yaw first: exact yaw
    P = (P - P.mean(0)) + c
    t = np.radians(yaw_deg); cy, sy = np.cos(t), np.sin(t)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Q = (P - c) @ Ry.T + c
    fr = P3.symmetry_frame(Q)
    return dict(pts3_y=Q.astype(np.float32), frame=fr, yaw_deg=fr["yaw_deg"], lm_y=Q[:, :2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="folder of (yawed) face images")
    ap.add_argument("--synthetic", nargs="+", help="near-frontal image(s); their mesh is rotated to 0/15/30/45/-30 deg")
    ap.add_argument("--modes", default="v84,foreshorten")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "face_landmarker.task"))
    ap.add_argument("--compact", action="store_true", help="only the contour each axis acts on (+face_width at the jaw)")
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    mesh = FaceMesh(a.model, with_pose=True)
    cfg = cfg_for()
    modes = a.modes.split(",")
    rows = []   # (source, yaw, mode, pair, stats)
    if a.synthetic:
      for sp in a.synthetic:
        al0 = PL.load_and_align(sp, cfg, mesh)
        if isinstance(al0, str):
            continue
        for yaw in (0, 15, 30, 45, -30):
            al = synth_al(al0, yaw)
            for m in modes:
                for key, amt in AXES.items():
                    d, dc = field_for(al, key, amt, cfg, m)
                    for pn, s in side_stats(al["pts3_y"], d, cfg["size"], dc, P3.canonical_landmarks(al["pts3_y"], al["frame"])[0]).items():
                        rows.append(("synth", yaw, m, key, pn, s))
                d = combo_field(al, cfg, m)
                rr, of, on, hf, hn = region_ratio(al["pts3_y"], d, cfg["size"])
                rows.append(("synth", yaw, m, "COMBO", "region", dict(near_px=on, far_px=of, near_hw=hn, far_hw=hf, near_rel=on / hn,
                              far_rel=of / hf, rel_ratio=rr, norm_ratio=rr, px_ratio=of / on if abs(on) > 1e-6 else float("nan"))))
    if a.real:
        import glob
        n = 0
        for p in sorted(glob.glob(os.path.join(a.real, "*.*"))):
            al = PL.load_and_align(p, cfg, mesh)
            if isinstance(al, str):
                continue
            if abs(al["yaw_deg"]) > 48:          # dataset uses --max-yaw-deg 45
                continue
            n += 1
            if n > a.limit: break
            for m in modes:
                for key, amt in AXES.items():
                    d, dc = field_for(al, key, amt, cfg, m)
                    for pn, s in side_stats(al["pts3_y"], d, cfg["size"], dc, P3.canonical_landmarks(al["pts3_y"], al["frame"])[0]).items():
                        rows.append(("real", abs(al["yaw_deg"]), m, key, pn, s))
                d = combo_field(al, cfg, m)
                rr, of, on, hf, hn = region_ratio(al["pts3_y"], d, cfg["size"])
                rows.append(("real", abs(al["yaw_deg"]), m, "COMBO", "region", dict(near_px=on, far_px=of, near_hw=hn, far_hw=hf, near_rel=on / hn,
                              far_rel=of / hf, rel_ratio=rr, norm_ratio=rr, px_ratio=of / on if abs(on) > 1e-6 else float("nan"))))
    import json, collections
    # aggregate
    bins = [(0, 8), (8, 22), (22, 36), (36, 60)]
    print(f"{'src':5s} {'yaw':>9s} {'mode':11s} {'axis':15s} {'contour':16s} n  near_px far_px near_rel% far_rel% far/near(rel) rel_norm far/near(px)")
    agg = collections.defaultdict(list)
    for src, yaw, m, key, pn, s in rows:
        if src == "synth":
            b = (yaw, yaw)
        else:
            b = next(bb for bb in bins if bb[0] <= yaw < bb[1]) if yaw < 60 else bins[-1]
        agg[(src, b, m, key, pn)].append(s)
    MATCH = {"face_width": "ear(234/454)", "cheek_width": "cheek(93/323)", "jaw_width": "jaw(172/397)",
             "forehead_width": "forehead(21/251)", "COMBO": "region"}
    out = []
    for (src, b, m, key, pn), L in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][3], kv[0][4], kv[0][2])):
        f = lambda k: float(np.nanmedian([x[k] for x in L]))
        r = dict(src=src, yaw=f"{b[0]}" if src == "synth" else f"{b[0]}-{b[1]}", mode=m, axis=key, contour=pn, n=len(L),
                 near_px=f("near_px"), far_px=f("far_px"), near_rel=100 * f("near_rel"), far_rel=100 * f("far_rel"),
                 rel_ratio=f("rel_ratio"), norm_ratio=f("norm_ratio"), px_ratio=f("px_ratio"))
        out.append(r)
        if a.compact and MATCH[key] != pn and not (key == "face_width" and pn == "jaw(172/397)"):
            continue
        print(f"{src:5s} {r['yaw']:>9s} {m:11s} {key:15s} {pn:16s} {len(L):2d} {r['near_px']:7.2f} {r['far_px']:6.2f} "
              f"{r['near_rel']:8.2f} {r['far_rel']:8.2f} {r['rel_ratio']:10.2f} {r['norm_ratio']:8.2f} {r['px_ratio']:10.2f}")
    mesh.close()
    json.dump(out, open("measure_far_side.json", "w"), indent=1)


if __name__ == "__main__":
    main()
