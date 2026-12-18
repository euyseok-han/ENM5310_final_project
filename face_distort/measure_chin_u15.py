"""Measure realized chin-length / jaw / eye displacements of the FEMALE natural pipeline on the
frontal mesh (2D path: same calls as pipeline.process_one without --pose3d).
usage: python measure_chin.py <face_distort root> [N] [size]"""
import sys, os, json
import numpy as np
root = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
size = int(sys.argv[3]) if len(sys.argv) > 3 else 512
sys.path.insert(0, root)
from fdlib import distortions as D
from fdlib.landmarks import IDX
L = np.load(os.path.join(root, "tests", "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2] * (size / 512.0)
G = size // 2
# spec exactly as generate_dataset (female, natural, defaults, no direction prior)
spec = D.spec_for_gender("female", D.DEFAULT_SPEC)
spec = D.spec_for_preset("natural", spec)
force_sign = {}
for k, m in D.UPDATE3_LOCKS.items():
    force_sign.setdefault(k, m)
for k, m in force_sign.items():
    if k in spec:
        spec[k] = dict(spec[k], mode=m)
prior = D.load_real_prior(gender="female")
geom = D.face_geometry(L)
sev_fn = D.parse_severity("natural")
CH, ML = IDX["CHIN"], IDX["LIP_LOW"]
mouth_ids = [IDX["MOUTH_R"], IDX["MOUTH_L"]]
def feats(lm):
    chin_len = lm[CH, 1] - 0.5 * (lm[mouth_ids[0], 1] + lm[mouth_ids[1], 1])
    jaw_w = abs(lm[172, 0] - lm[397, 0])
    chin_w = abs(lm[176, 0] - lm[400, 0])
    eye_w = 0.5 * (np.linalg.norm(lm[33] - lm[133]) + np.linalg.norm(lm[263] - lm[362]))
    eye_h = 0.5 * (abs(lm[159, 1] - lm[145, 1]) + abs(lm[386, 1] - lm[374, 1]))
    eye_line = 0.25 * (lm[33, 1] + lm[133, 1] + lm[263, 1] + lm[362, 1])
    mouth_y = 0.5 * (lm[mouth_ids[0], 1] + lm[mouth_ids[1], 1])
    nose_len = lm[IDX["NOSE_TIP"], 1] - eye_line
    midface = mouth_y - eye_line
    return np.array([lm[CH, 1], chin_len, jaw_w, chin_w, eye_w, eye_h, nose_len, midface])
f0 = feats(L)
rows = []
for i in range(N):
    rng = np.random.default_rng([0, 12345, i])
    sev = sev_fn(rng)
    P = D.sample_params(rng, spec, sev, 1.0, gender="female", force_sign=force_sign, sample_all=True,
                        sigma_scale=0.30, morph_scale=1.0, width_asym_prob=0.18)
    d, rs, info = D.build_and_clip_grouped(geom, P, L, size, G, 0.5, 2.75, prior=prior)
    tname, tscale = D.sample_severity_tier(rng)
    d = (d * tscale).astype(np.float32)
    d, js, jmin = D.scale_field_to_jac(d, size, min_jac=0.5)
    lm_x = L + D.sample_field(d, L, size)
    df = feats(lm_x) - f0
    rev = P.get("reversed") or []
    rows.append(dict(chin_length=float(P.get("chin_length") or 0), chin_tip=float(P.get("chin_tip_length") or 0),
                     lfs=float(P.get("lower_face_scale") or 0), face_length=float(P.get("face_length") or 0),
                     flat=float(P.get("flat_jawline") or 0), eye_w=float(P.get("eye_width") or 0),
                     eye_o=float(P.get("eye_opening") or 0),
                     mouth_drop=abs(float(P.get("midface_length") or 0)) + abs(float(P.get("philtrum_length") or 0)) + abs(float(P.get("mouth_vertical") or 0)),
                     rlen=float(info.get("rscale_length", 1.0)), tier=tname, tscale=tscale, js=js,
                     d_chin_y=df[0], d_chin_len=df[1], d_jaw_w=df[2], d_chin_w=df[3], d_eye_w=df[4], d_eye_h=df[5], d_nose_len=df[6], d_midface=df[7], wf=str((info.get("length") or {}).get("worst_feat")),
                     rev=rev))
out = os.environ.get("MEASURE_OUT")
if out:
    json.dump(rows, open(out, "w"))
A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("tier", "rev", "wf")}
def pct(x): return " ".join(f"{q}:{np.percentile(x, q):+.2f}" for q in (1, 5, 25, 50, 75, 95, 99))
fw = geom["fw"]
print(f"size={size} fw={fw:.1f}px  N={N}  base chin_len={f0[1]:.1f}px")
dcl = A["d_chin_len"]
print("realized d chin_len (lm_x - lm_y, + = longer chin in distorted x):", pct(dcl))
for thr in (1.0, 2.0, 4.0):
    print(f"  |d|>{thr}px: longer {np.mean(dcl>thr)*100:.1f}%  shorter {np.mean(dcl<-thr)*100:.1f}%")
on = A["chin_length"] != 0
print(f"chin_length active {on.mean()*100:.1f}%; param>0 {np.mean(A['chin_length']>0)*100:.1f}%, param<0 (reverse) {np.mean(A['chin_length']<0)*100:.1f}%")
print(f"chin_tip active {np.mean(A['chin_tip']!=0)*100:.1f}% (neg {np.mean(A['chin_tip']<0)*100:.1f}%); lower_face_scale neg {np.mean(A['lfs']<0)*100:.1f}%; mouth_drop>0 {np.mean(A['mouth_drop']>0)*100:.1f}%")
neg = A["chin_length"] < 0
if neg.any():
    print("  when chin_length reversed (shorten draw): realized d chin_len", pct(dcl[neg]), f" share actually shorter(<-1px) {np.mean(dcl[neg]<-1)*100:.1f}%")
    print("     of those, mouth_drop>0:", f"{np.mean(A['mouth_drop'][neg]>0)*100:.1f}%")
pos = A["chin_length"] > 0
print("  when chin_length lengthen draw: realized", pct(dcl[pos]))
print("  chin_length-only isolated px per unit: see isolate section")
print("d jaw width px:", pct(A["d_jaw_w"]), f" narrower(<-2px) {np.mean(A['d_jaw_w']<-2)*100:.1f}% wider(>2) {np.mean(A['d_jaw_w']>2)*100:.1f}%")
print("d chin width px:", pct(A["d_chin_w"]))
print("d eye width px:", pct(A["d_eye_w"]), f" bigger(>1px) {np.mean(A['d_eye_w']>1)*100:.1f}% smaller(<-1) {np.mean(A['d_eye_w']<-1)*100:.1f}%")
print("d eye opening px:", pct(A["d_eye_h"]), f" bigger(>0.5px) {np.mean(A['d_eye_h']>0.5)*100:.1f}% smaller {np.mean(A['d_eye_h']<-0.5)*100:.1f}%")
from collections import Counter
print("length-group clip trigger (worst_feat when clipped):", Counter(r["wf"] for r in rows if r["rlen"] < 0.99).most_common(6))
print("d nose_len px:", pct(A["d_nose_len"]), "  d midface px:", pct(A["d_midface"]))
print("rscale_length:", pct(A["rlen"]), " clipped(<0.99)", f"{np.mean(A['rlen']<0.99)*100:.1f}%")
print("rscale_length when chin_length<0:", pct(A["rlen"][neg]) if neg.any() else "-")
# isolated per-axis max (strongest z=2, severity 1.15, tier 1) through the length-group clip
def iso(key, val, extra=None):
    P = {k: 0.0 for k in spec}; P[key] = val; P["active"] = [key]; P.update(extra or {})
    d, rs, info = D.build_and_clip_grouped(geom, P, L, size, G, 0.5, 2.75, prior=prior)
    d, js, _ = D.scale_field_to_jac(d, size, 0.5)
    lm = L + D.sample_field(d, L, size)
    df = feats(lm) - f0
    return df, rs
print("isolated (natural max z=2 x sev 1.15 x sigma_scale .3):")
for key in ("chin_length", "chin_tip_length", "lower_face_scale", "face_length", "flat_jawline", "eye_width", "eye_opening", "chin_width"):
    s = spec[key]; mx = 2.0 * s["sigma"] * 0.30 * 1.15
    for sgn in (+1, -1):
        rsc = s.get("reverse_scale") or 1.0
        ugly = -1 if s.get("mode") == "neg" else +1
        v = sgn * mx * (1.0 if sgn == ugly else (rsc if s.get("reverse_frac") else 1.0))
        if key == "flat_jawline": v = min(abs(v), D.FLAT_JAW_AMT_MAX) * sgn
        df, rs = iso(key, v)
        print(f"  {key:16s} val={v:+.4f}  d_chin_y={df[0]:+.2f} d_chin_len={df[1]:+.2f} d_jaw_w={df[2]:+.2f} d_chin_w={df[3]:+.2f} d_eye_w={df[4]:+.2f} d_eye_h={df[5]:+.2f}  rscale={rs:.2f}")
