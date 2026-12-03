"""Measure head yaw (degrees) over a folder of photos, for dataset planning (update10).

    python measure_yaw.py --src <folder> --out yaw_report [--limit N] [--min-face 0]

Writes <out>/yaw.csv (one row per image) and <out>/summary.json:
  * yaw histogram in bins 0-10, 10-20, 20-30, 30-45, 45+ (|yaw|, symmetry-plane method)
  * MediaPipe detection failures (with an OpenCV Haar frontal/profile cross-check, so
    'no face at all' is separated from 'face present but MediaPipe missed it')
  * landmark stability per bin: mirror-consistency error (detect on the image and on its
    horizontal flip; mean landmark disagreement / inter-ocular distance)
  * a fit of the legacy yaw_ratio (used by --max-yaw) to degrees
"""
import argparse, csv, json, os, sys
import cv2
import numpy as np

from fdlib.landmarks import FaceMesh, pose_angles, yaw_ratio
from fdlib import pose3d

BINS = [(0, 10), (10, 20), (20, 30), (30, 45), (45, 999)]
BIN_NAMES = ["0-10", "10-20", "20-30", "30-45", "45+"]
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def bin_of(a):
    a = abs(a)
    for n, (lo, hi) in zip(BIN_NAMES, BINS):
        if lo <= a < hi:
            return n
    return BIN_NAMES[-1]


def biggest(faces):
    return max(faces, key=lambda f: np.ptp(f["pts"][:, 0]) * np.ptp(f["pts"][:, 1]))


def iod(p):
    return float(np.linalg.norm(p[468, :2] - p[473, :2])) if p.shape[0] > 473 else \
        float(np.linalg.norm(p[33, :2] - p[263, :2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="yaw_report")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-face", type=int, default=0, help="skip faces with inter-ocular < this many px")
    ap.add_argument("--no-mirror", action="store_true", help="skip the (2x slower) mirror test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith(EXTS))
    if a.limit:
        files = files[:a.limit]
    fm = FaceMesh(num_faces=4, with_pose=True)
    haar_f = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    haar_p = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    F = pose3d.flip_idx()
    rows = []
    for i, fn in enumerate(files):
        img = cv2.imread(os.path.join(a.src, fn))
        r = dict(file=fn)
        if img is None:
            r["status"] = "unreadable"; rows.append(r); continue
        faces = fm.detect3d(img)
        r["n_faces"] = len(faces)
        if not faces:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            s = min(1.0, 1200 / max(g.shape))
            g = cv2.resize(g, None, fx=s, fy=s) if s < 1 else g
            mn = (int(40 * s) or 20,) * 2
            nf = len(haar_f.detectMultiScale(g, 1.1, 6, minSize=mn))
            npf = len(haar_p.detectMultiScale(g, 1.1, 6, minSize=mn)) + \
                len(haar_p.detectMultiScale(cv2.flip(g, 1), 1.1, 6, minSize=mn))
            r["status"] = "mp_fail_haar_frontal" if nf else ("mp_fail_haar_profile" if npf else "no_face")
            rows.append(r); continue
        f = biggest(faces)
        p = f["pts"]
        if iod(p) < a.min_face:
            r["status"] = "too_small"; rows.append(r); continue
        fr = pose3d.symmetry_frame(p)
        r.update(status="ok", yaw_sym=round(fr["yaw_deg"], 2), sym_resid_iod=round(fr["resid"] / max(iod(p), 1), 4),
                 yaw_ratio=round(float(yaw_ratio(p[:, :2])), 4), iod_px=round(iod(p), 1))
        if f["pose"] is not None:
            y, pi, ro = pose_angles(f["pose"])
            r.update(yaw_mp=round(y, 2), pitch_mp=round(pi, 2), roll_mp=round(ro, 2))
        if not a.no_mirror:
            m = fm.detect3d(cv2.flip(img, 1))
            if m:
                W = img.shape[1]
                cand = []
                for mf in m:
                    q = mf["pts"][:, :2].copy(); q[:, 0] = W - 1 - q[:, 0]; q = q[F]
                    cand.append(np.linalg.norm(q - p[:, :2], axis=1).mean())
                r["mirror_nme"] = round(float(min(cand)) / max(iod(p), 1), 4)
            else:
                r["mirror_nme"] = ""
                r["mirror_miss"] = 1
        rows.append(r)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    fm.close()

    keys = ["file", "status", "n_faces", "yaw_sym", "yaw_mp", "pitch_mp", "roll_mp", "yaw_ratio",
            "sym_resid_iod", "mirror_nme", "mirror_miss", "iod_px"]
    with open(os.path.join(a.out, "yaw.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    ok = [r for r in rows if r.get("status") == "ok"]
    st = {}
    for r in rows:
        st[r.get("status")] = st.get(r.get("status"), 0) + 1
    hist = {}
    for n in BIN_NAMES:
        sel = [r for r in ok if bin_of(r["yaw_sym"]) == n]
        nm = [r["mirror_nme"] for r in sel if r.get("mirror_nme") not in ("", None)]
        hist[n] = dict(count=len(sel), frac_of_detected=round(len(sel) / max(len(ok), 1), 4),
                       mirror_nme_median=round(float(np.median(nm)), 4) if nm else None,
                       mirror_nme_p90=round(float(np.percentile(nm, 90)), 4) if nm else None,
                       mirror_miss=sum(1 for r in sel if r.get("mirror_miss")),
                       multi_face=sum(1 for r in sel if r.get("n_faces", 0) > 1))
    # yaw_ratio -> degrees calibration (odd cubic through origin is overkill; use binned medians + linear fit)
    calib = None
    yr = np.array([abs(r["yaw_ratio"]) for r in ok]); yd = np.array([abs(r["yaw_sym"]) for r in ok])
    if len(ok) >= 10:
        sel = yd < 50
        k = float(np.sum(yr[sel] * yd[sel]) / max(np.sum(yr[sel] ** 2), 1e-9))
        def deg_at(t):
            m = np.abs(yr - t) < 0.03
            return round(float(np.median(yd[m])), 1) if m.sum() >= 3 else round(k * t, 1)
        calib = dict(deg_per_unit_linear=round(k, 1), ratio_0_15_deg=deg_at(0.15), ratio_0_30_deg=deg_at(0.30),
                     corr=round(float(np.corrcoef(yr, yd)[0, 1]), 3))
    agree = None
    both = [r for r in ok if "yaw_mp" in r]
    if both:
        d = np.array([abs(abs(r["yaw_sym"]) - abs(r["yaw_mp"])) for r in both])
        agree = dict(n=len(both), median_abs_diff_deg=round(float(np.median(d)), 2),
                     p90_abs_diff_deg=round(float(np.percentile(d, 90)), 2))
    summ = dict(src=a.src, n_images=len(rows), status=st, histogram_abs_yaw_deg=hist,
                yaw_ratio_calibration=calib, sym_vs_mediapipe_matrix=agree)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
