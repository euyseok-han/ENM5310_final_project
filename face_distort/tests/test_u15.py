"""u15: female eyes two-sided, full-size chin/lower-face reverse, visible two-sided chin length
(realism-clip stats fix), and the self-correction pair math (make_selfcorr_pairs.py).
python tests/test_u15.py      (or: python -m pytest tests/test_u15.py)"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fdlib import distortions as D
from fdlib.landmarks import IDX
import make_selfcorr_pairs as SC

SIZE, G = 512, 256
L = np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2]


def pipeline_spec(gender):
    spec = D.spec_for_gender(gender, D.DEFAULT_SPEC)
    spec = D.spec_for_preset("natural", spec)
    for k, m in D.UPDATE3_LOCKS.items():
        spec[k] = dict(spec[k], mode=m)
    return D.spec_for_gender(gender, spec)


def draw(spec, i, seed=0, gender="female"):
    rng = np.random.default_rng([seed, i])
    sev = D.parse_severity("natural")(rng)
    return D.sample_params(rng, spec, sev, 1.0, sample_all=True, sigma_scale=0.30, gender=gender,
                           force_sign=dict(D.UPDATE3_LOCKS))


def _without_u15(fn):
    saved = dict(D.FEMALE_U15_OVERRIDES)
    D.FEMALE_U15_OVERRIDES.clear()
    try:
        return fn()
    finally:
        D.FEMALE_U15_OVERRIDES.update(saved)


def test_version():
    assert D.DATASET_VERSION == "v8.4m3u15"


def test_male_and_all_unchanged():
    for g in ("male", "all"):
        assert pipeline_spec(g) == _without_u15(lambda: pipeline_spec(g)), g
        gg = g if g != "all" else ""
        for i in range(150):
            assert draw(pipeline_spec(g), i, 3, gg) == _without_u15(lambda: draw(pipeline_spec(g), i, 3, gg))
    assert D.DEFAULT_SPEC["chin_length"] == dict(p=0.30, sigma=0.0385, mode="pos")
    assert "lock_exempt" not in D.DEFAULT_SPEC["eye_width"]


def test_female_spec_u15_and_ugly_max_not_reduced():
    sp, old = pipeline_spec("female"), _without_u15(lambda: pipeline_spec("female"))
    fs = dict(D.UPDATE3_LOCKS)
    assert sp["eye_width"]["lock_exempt"] and sp["eye_opening"]["lock_exempt"]
    for k in ("eye_width", "eye_opening"):
        pre = old[k]          # female spec before u15: its own reverse values must be kept
        if pre.get("reverse_frac"):
            assert (sp[k]["reverse_frac"], sp[k]["reverse_scale"]) == (pre["reverse_frac"], pre["reverse_scale"]), k
        rf, rs = sp[k]["reverse_frac"], sp[k]["reverse_scale"]
        assert rf > 0 and rs > 0 and sp[k]["mode"] == "neg", k
        lo, hi = D.axis_sample_max(k, sp, force_sign=fs)
        lo0, hi0 = D.axis_sample_max(k, old, force_sign=fs)
        assert abs(lo - lo0) < 1e-9 and hi0 == 0.0 and abs(hi - rs * abs(lo)) < 1e-4, (k, lo, hi, lo0, hi0)
    for k in ("chin_width", "lower_face_scale", "chin_length", "chin_tip_length"):
        assert sp[k]["mode"] == "pos" and sp[k]["reverse_scale"] == 1.0, k
        lo, hi = D.axis_sample_max(k, sp, force_sign=fs)
        lo0, hi0 = D.axis_sample_max(k, old, force_sign=fs)
        assert hi >= hi0 - 1e-9 and abs(lo + hi) < 1e-4, (k, lo, hi, lo0, hi0)   # ugly max kept, equal reverse
    for k in ("face_width", "cheek_width", "jaw_width", "flat_jawline", "double_chin", "nostril_width"):
        assert sp[k] == old[k], k


def test_female_reverse_draws_happen():
    sp = pipeline_spec("female")
    n = 5000
    cnt = {k: [0, 0] for k in ("eye_width", "eye_opening", "chin_length", "chin_tip_length", "chin_width",
                                "lower_face_scale")}
    for i in range(n):
        P = draw(sp, i, seed=11)
        assert "eye_width" not in P["force_sign"] and "eye_opening" not in P["force_sign"]
        for k in cnt:
            v = float(P[k])
            cnt[k][0] += v > 0
            cnt[k][1] += v < 0
    want = {k: float(sp[k]["reverse_frac"]) for k in cnt}
    for k, (p, ng) in cnt.items():
        ugly_is_neg = k.startswith("eye")
        rev = (p if ugly_is_neg else ng) / max(p + ng, 1)
        assert abs(rev - want[k]) < 0.05, (k, rev, p, ng)


def _chin_dy(P, gender="female"):
    g = D.face_geometry(L)
    prior = D.load_real_prior(gender=gender)
    d, rs, _ = D.build_and_clip_grouped(g, P, L, SIZE, G, 0.5, 2.75, prior=prior)
    d, _, _ = D.scale_field_to_jac(d, SIZE, 0.5)
    lm = L + D.sample_field(d, L, SIZE)
    return float(lm[IDX["CHIN"], 1] - L[IDX["CHIN"], 1]), rs


def test_chin_length_visible_both_ways():
    sp = pipeline_spec("female")
    for k in ("chin_length", "chin_tip_length"):
        lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
        for v, sgn in ((hi, 1), (lo, -1)):
            P = {kk: 0.0 for kk in sp}
            P.update({k: v, "active": [k], "gender": "female"})
            dy, rs = _chin_dy(P)
            # u14: lengthening was clipped to ~2 px (rscale ~0.4) by mis-calibrated chin_jut stats
            assert sgn * dy > 5.0 and rs > 0.99, (k, v, dy, rs)


def test_female_chin_stats_only_for_female_prior():
    g = D.face_geometry(L)
    pf = dict(D.load_real_prior(gender="female") or {})
    pm = dict(pf, _gender="male")
    _, df = D.feature_zmax(g, prior=pf)
    _, dm = D.feature_zmax(g, prior=pm)
    assert df["chin_jut"] < 2.0 and df["chin_tip"] < 2.0, df          # real mesh is an ordinary face
    assert dm["chin_jut"] > 5.0 and dm["chin_tip"] > 5.0, dm          # male keeps the old defaults


# ------------------------------------------------------------------ self-correction math
def _smooth_field(seed, amp, S=256, sig=18.0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((S, S, 2)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sig)
    f *= amp / max(float(np.abs(f).max()), 1e-6)
    return f


def _texture(S=256, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((S, S, 3)).astype(np.float32) * 255
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def test_selfcorr_composition_and_target_flow():
    S = 256
    x = _texture(S)
    d = _smooth_field(1, 7.0, S)                  # dataset flow: y(p) = x(p + d(p))
    y = SC.pull_image(x, d)
    f1 = _smooth_field(2, 4.0, S)                 # "model" flows of two passes
    f2 = _smooth_field(3, 3.0, S)
    F1 = SC.compose_pull(None, f1)
    z1 = SC.pull_image(x, F1)
    F2 = SC.compose_pull(F1, f2)
    z2 = SC.pull_image(x, F2)
    z2_chain = SC.pull_image(z1, f2)              # what run_recursive does (resample each pass)
    m = np.zeros((S, S), bool); m[24:-24, 24:-24] = True
    err = lambda a, b: float(np.abs(a.astype(np.float32) - b.astype(np.float32))[m].mean())
    assert err(z2, z2_chain) < 1.5, err(z2, z2_chain)
    for F, z in ((F1, z1), (F2, z2)):
        D_, resid = SC.solve_target_flow(d, F, mask=m)
        assert resid < 0.05, resid
        rec = SC.pull_image(z, D_)                # y_hat(p) = z(p + D(p))
        base = err(z, y)
        assert err(rec, y) < 0.25 * base and err(rec, y) < 2.0, (err(rec, y), base)
        assert err(SC.pull_image(z, d), y) > 2 * err(rec, y)   # the old flow d is NOT the right target
        # landmarks: lm_z = p + D(p) is the point of z showing y's point p
        rng = np.random.default_rng(5)
        p = rng.uniform(40, S - 40, (200, 2)).astype(np.float32)
        q = p + SC.sample_points(D_, p)
        lhs = q + SC.sample_points(F, q)              # x-location seen at q in z
        rhs = p + SC.sample_points(d, p)              # x-location seen at p in y
        assert float(np.abs(lhs - rhs).max()) < 0.05
    # identity rows: d = 0 -> D = inverse of the model's composite pull
    D0, r0 = SC.solve_target_flow(np.zeros_like(d), F1, mask=m)
    assert r0 < 0.05 and err(SC.pull_image(z1, D0), x) < 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
