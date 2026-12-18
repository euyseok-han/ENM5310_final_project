"""u14: female two-sided chin/nose/width + opt-in partial-path samples (--path-fracs).
python tests/test_u14_paths.py      (or: python -m pytest tests/test_u14_paths.py)"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fdlib import distortions as D
from fdlib import pipeline as PL

SIZE, SS, G = 512, 2, 256
L = np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2]
REV = ("chin_width", "chin_length", "chin_tip_length", "lower_face_scale",
       "nostril_width", "nose_tip_width", "nose_bridge_width", "nose_length")


def pipeline_spec(gender):
    """Same order as generate_dataset.py + pipeline.py (spec_for_gender re-applied per job)."""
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


def _without_u14(fn):
    saved = dict(D.FEMALE_U14_OVERRIDES)
    D.FEMALE_U14_OVERRIDES.clear()
    try:
        return fn()
    finally:
        D.FEMALE_U14_OVERRIDES.update(saved)


def _without_u15(fn):
    """u15 adds FEMALE_U15_OVERRIDES on top of u14; the u14 assertions below test the u14 layer alone."""
    saved = dict(getattr(D, "FEMALE_U15_OVERRIDES", {}))
    D.FEMALE_U15_OVERRIDES.clear()
    try:
        return fn()
    finally:
        D.FEMALE_U15_OVERRIDES.update(saved)


# ---------------------------------------------------------------- spec
def test_male_and_all_specs_unchanged():
    for g in ("male", "all"):
        assert pipeline_spec(g) == _without_u14(lambda: pipeline_spec(g)), g
        for i in range(200):          # identical draws (same rng stream)
            gg = g if g != "all" else ""
            assert draw(pipeline_spec(g), i, 3, gg) == _without_u14(lambda: draw(pipeline_spec(g), i, 3, gg))
    assert D.DEFAULT_SPEC["face_width"]["narrow_frac"] == 0.12
    assert all("reverse_frac" not in D.DEFAULT_SPEC[k] for k in REV)


def test_female_spec_u14():
    sp = _without_u15(lambda: pipeline_spec("female"))                     # u15: test the u14 layer
    old = _without_u15(lambda: _without_u14(lambda: pipeline_spec("female")))
    U14 = D.FEMALE_U14_OVERRIDES   # u14 shipped 0.30 / 0.7; Sky's later file may set other values
    for k in REV:
        rf, rs = U14[k]["reverse_frac"], U14[k]["reverse_scale"]
        assert sp[k]["mode"] == "pos" and sp[k]["reverse_frac"] == rf and sp[k]["reverse_scale"] == rs, k
        # ugly side unchanged: same p / sigma / tail, same positive max
        for kk in ("p", "sigma", "tail", "mode"):
            assert sp[k].get(kk) == old[k].get(kk), (k, kk)
        lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
        lo0, hi0 = D.axis_sample_max(k, old, force_sign=dict(D.UPDATE3_LOCKS))
        assert hi == hi0 and lo0 == 0.0 and abs(lo + rs * hi) < 1e-4, (k, lo, hi, lo0, hi0)
    for k in ("face_width", "cheek_width"):
        assert sp[k]["mode"] == "bias_pos" and sp[k]["narrow_frac"] == U14[k]["narrow_frac"]
        assert {a: b for a, b in sp[k].items() if a != "narrow_frac"} == \
               {a: b for a, b in old[k].items() if a != "narrow_frac"}
    for k in ("double_chin", "flat_jawline", "eye_vertical", "forehead_height", "jaw_width"):
        assert sp[k] == old[k], k
    # Sky 2026-12-08 hand edits preserved
    assert (sp["eye_vertical"]["p"], sp["eye_vertical"]["sigma"], sp["eye_vertical"]["mode"]) == (0.35, 0.08, "signed")
    fh = sp["forehead_height"]
    assert (fh["p"], fh["sigma"], fh.get("profile")) == (0.50, 0.065, "shift")


def test_female_sampling_two_sided():
    sp = _without_u15(lambda: pipeline_spec("female"))                     # u15: test the u14 layer
    n = 6000
    pos = {k: 0 for k in REV + ("face_width", "cheek_width")}
    neg = dict(pos)
    nostril_rev_ok = 0
    for i in range(n):
        P = draw(sp, i, seed=7)
        for k in pos:
            v = float(P[k])
            pos[k] += v > 0
            neg[k] += v < 0
        if float(P["nostril_width"]) < 0:
            assert "nostril_width" in P["reversed"] and not P["force_ala_widen"]
            nostril_rev_ok += 1
        elif float(P["nostril_width"]) > 0:
            assert P["force_ala_widen"]
        assert float(P["double_chin"]) >= 0 and float(P["flat_jawline"]) >= 0
    for k in REV:
        f = neg[k] / max(pos[k] + neg[k], 1)
        want = D.FEMALE_U14_OVERRIDES[k]["reverse_frac"]
        assert abs(f - want) < 0.05, (k, f, want)
    for k in ("face_width", "cheek_width"):
        f = neg[k] / max(pos[k] + neg[k], 1)
        want = D.FEMALE_U14_OVERRIDES[k]["narrow_frac"]
        assert abs(f - want) < 0.05, (k, f, want)
    assert nostril_rev_ok > 100


def test_reversed_nostril_narrows_alae():
    g = D.face_geometry(L)
    P = {k: 0.0 for k in pipeline_spec("female")}
    P.update(gender="female", nostril_width=-0.06, reversed=["nostril_width"], force_ala_widen=False,
             force_sign={})
    d = D.build_field(g, P, SIZE, G, 0.5)
    r, l = D.IDX.get("R_ALA", 129), D.IDX.get("L_ALA", 358)
    lm_x = L + D.sample_field(d, L, SIZE)
    assert abs(lm_x[l, 0] - lm_x[r, 0]) < abs(L[l, 0] - L[r, 0]) - 0.3   # narrower in x


# ---------------------------------------------------------------- path samples
def _texture():
    rng = np.random.default_rng(0)
    img = rng.random((SIZE * SS, SIZE * SS, 3)).astype(np.float32) * 255
    img = cv2.GaussianBlur(img, (0, 0), 3.0)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def _field():
    g = D.face_geometry(L)
    sp = pipeline_spec("female")
    best = None
    for i in range(60):
        P = draw(sp, i, seed=5)
        d, _, _ = D.build_and_clip_grouped(g, P, L, SIZE, G, 0.5, 2.75)
        d, _, jm = D.scale_field_to_jac(d, SIZE, min_jac=0.5)
        m = float(np.abs(d).max())
        if jm > 0.5 and (best is None or m > best[1]):
            best = (d, m)
    assert best[1] > 3.0, best[1]
    return best[0]


def _restore(x, flow):
    """y_hat(p) = x(p + flow(p)) at output resolution (the training convention)."""
    fl = cv2.resize(flow, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) * 1.0   # flow is in output px
    xs = np.arange(SIZE, dtype=np.float32)
    return cv2.remap(x, xs[None, :] + fl[..., 0], xs[:, None] + fl[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def _err(a, b, m):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32))[m].mean())


def test_parse_and_id_share():
    assert PL.parse_path_fracs(None) == () and PL.parse_path_fracs("") == () and PL.parse_path_fracs("off") == ()
    assert PL.parse_path_fracs("0.6,0.3,-0.2") == (0.6, 0.3, -0.2)
    for bad in ("0.6,0", "2.0"):
        try:
            PL.parse_path_fracs(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert abs(PL.id_pairs_expected(0.05, 5) - 0.05 * 5 / 0.95) < 1e-12        # unchanged default
    e = PL.id_pairs_expected(0.05, 5, 3)
    assert abs(e / (e + 20) - 0.05) < 1e-9                                     # 5% of ALL pairs
    import generate_dataset as gd
    a = gd.build_parser().parse_args(["--input", "x", "--output", "y"])
    assert a.path_fracs is None and a.path_prob == 1.0                          # default off


def test_path_samples_convention():
    crop_ws = _texture()
    d = _field()
    interp = cv2.INTER_LANCZOS4
    y = D.apply_pull_map(crop_ws, np.zeros_like(d), SIZE, SS, interp)          # GT rendered the same way
    # full variant exactly as pipeline.process_one renders it
    u1, _ = D.invert_flow(d, SIZE)
    x1 = D.apply_pull_map(crop_ws, u1, SIZE, SS, interp)
    lm1 = L + D.sample_field(d, L, SIZE)
    face = cv2.resize((np.linalg.norm(d, axis=-1) > 0.5).astype(np.uint8), (SIZE, SIZE),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    face[:8] = face[-8:] = False; face[:, :8] = face[:, -8:] = False
    assert face.sum() > 2000

    # t = 1 reproduces the full distorted x bit-exactly
    p1 = PL.render_path_sample(crop_ws, L, d, 1.0, SIZE, SS, interp, 0.5)
    assert np.array_equal(p1["x_img"], x1) and np.array_equal(p1["dfield"], d)
    assert np.allclose(p1["lm_x"], lm1)

    e_full = _err(x1, y, face)
    prev = e_full
    for t in (0.6, 0.3, 0.02):
        pt = PL.render_path_sample(crop_ws, L, d, t, SIZE, SS, interp, 0.5)
        assert pt is not None
        assert np.allclose(pt["dfield"], t * d, atol=1e-6)                     # saved flow = t * d
        assert np.allclose(pt["lm_x"] - L, t * (lm1 - L), atol=0.05)            # landmarks scale with t
        e = _err(pt["x_img"], y, face)
        assert e < prev, (t, e, prev)                                           # closer to GT as t -> 0
        prev = e
        rec = _restore(pt["x_img"], pt["dfield"])
        assert _err(rec, y, face) < 0.5 * e, (t, _err(rec, y, face), e)        # t*d restores x_t -> y
    assert prev < 0.15 * e_full                                                 # t ~ 0 is ~GT

    # t < 0: past the GT on the opposite side; saved flow points back to the GT
    pn = PL.render_path_sample(crop_ws, L, d, -0.2, SIZE, SS, interp, 0.5)
    assert pn is not None and pn["jmin"] > 0.5
    dl_full, dl_neg = lm1 - L, pn["lm_x"] - L
    big = np.linalg.norm(dl_full, axis=1) > 1.0
    assert big.sum() > 10
    cos = (dl_full[big] * dl_neg[big]).sum(1) / (np.linalg.norm(dl_full[big], axis=1) *
                                                 np.linalg.norm(dl_neg[big], axis=1))
    assert (cos < -0.99).all()                                                  # moved the opposite way
    e = _err(pn["x_img"], y, face)
    rec = _restore(pn["x_img"], pn["dfield"])
    wrong = _restore(pn["x_img"], -pn["dfield"])
    assert _err(rec, y, face) < 0.5 * e < _err(wrong, y, face)                 # sign: back toward GT
    # x_neg and x_full sit on opposite sides of y
    assert _err(pn["x_img"], x1, face) > max(e, _err(x1, y, face)) * 0.99


def test_path_fold_is_skipped():
    d = np.zeros((G, G, 2), np.float32)
    xs = np.arange(G, dtype=np.float32) * (SIZE / G)
    d[..., 0] = 0.9 * (xs[None, :] - SIZE / 2)          # strong stretch: J = 1.9 at t=1
    assert float(D.jacobian_det(d, SIZE).min()) > 0.5
    crop_ws = _texture()
    assert PL.render_path_sample(crop_ws, L, d, 0.5, SIZE, SS, cv2.INTER_CUBIC, 0.5) is not None
    # t = -0.6 -> J = 1 - 0.54 = 0.46 <= 0.5 -> skipped
    assert PL.render_path_sample(crop_ws, L, d, -0.6, SIZE, SS, cv2.INTER_CUBIC, 0.5) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
