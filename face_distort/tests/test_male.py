"""Male model: spec values, sampling directions / rates, male-only axes and their fields.
python tests/test_male.py      (or: python -m pytest tests/test_male.py)"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fdlib import distortions as D
from fdlib.landmarks import GROUPS, IDX, forehead_points
from common import dataset_spec, draw as _draw, mesh2d

TWO_SIDED = ("face_width", "jaw_width", "chin_width", "gonial_angle", "chin_length", "chin_tip_length",
             "lower_face_scale", "face_length", "eye_width", "eye_opening")
NEW = tuple(D.MALE_EXTRA_AXES)
L = mesh2d()
G = D.face_geometry(L)
SIZE = 512


def pipeline_spec(gender):
    return dataset_spec(gender)


def draw(spec, i, seed=0, gender="male"):
    return _draw(spec, i, seed=seed, gender=gender)


def test_male_samples_directions_and_rates():
    sp = pipeline_spec("male")
    n = 12000
    on = {k: 0 for k in sp}
    pos = {k: [] for k in TWO_SIDED}
    neg = {k: [] for k in TWO_SIDED}
    for i in range(n):
        P = draw(sp, i, seed=21)
        assert float(P["flat_jawline"]) >= 0.0
        assert float(P["brow_arch"]) <= 0.0       # brow_eye_gap inherits the female reverse side (two-sided)
        assert float(P["nostril_width"]) >= 0.0 and float(P["eye_asym_scale"]) <= 0.0   # one-sided
        assert abs(float(P["nose_deviate"])) <= D.NOSE_DEVIATE_AMT_MAX + 1e-9
        fw = abs(float(P["face_width"]))
        cap = D.WIDTH_ASYM_AMT_MAX if P["width_asym_tier"] != "none" else D.WIDTH_AMT_MAX
        assert fw <= cap + 1e-9
        for k in sp:
            on[k] += float(P.get(k) or 0.0) != 0.0
        for k in TWO_SIDED:
            v = float(P[k])
            (pos[k] if v > 0 else neg[k] if v < 0 else []).append(abs(v))
    for k, s in sp.items():
        p = float(s["p"])
        if k == "jaw_rounding":     # dropped when flat_jawline is on
            p = p * (1.0 - float(sp["flat_jawline"]["p"]))
        tol = 4.5 * (max(p * (1 - p), 1e-4) / n) ** 0.5 + 1e-3
        assert abs(on[k] / n - p) <= tol, (k, p, on[k] / n)
    for k in TWO_SIDED:
        assert len(pos[k]) > 50 and len(neg[k]) > 50, (k, len(pos[k]), len(neg[k]))
    for k in ("eye_width", "eye_opening"):
        lo, hi = D.axis_sample_max(k, sp)
        assert max(pos[k]) <= hi + 1e-9 and max(neg[k]) <= -lo + 1e-9, (k, max(pos[k]), hi, max(neg[k]), lo)
        assert np.mean(pos[k]) < 0.7 * np.mean(neg[k]) and len(pos[k]) < 0.5 * len(neg[k]), k
    jw = len(neg["jaw_width"]) / (len(neg["jaw_width"]) + len(pos["jaw_width"]))
    assert 0.45 < jw < 0.55, jw


def test_male_field_narrows_jaw_and_shortens_chin():
    g = G
    size, cx = 512, g["cx"]
    base = {k: 0.0 for k in D.DEFAULT_SPEC}
    base.update(active=[], gender="male")

    def field(**kv):
        P = dict(base, **kv)
        return D.build_field(g, P, size)

    def at(d, i):
        return D.sample_field(d, L[[i]].astype(np.float32), size)[0]
    # restoration flow d: feature at p in y sits at p + d(p) in x
    d = field(jaw_width=-0.04)
    assert at(d, 58)[0] * np.sign(L[58, 0] - cx) < -0.5          # gonion moved inward in x
    d = field(chin_length=-0.03)
    assert at(d, 152)[1] < -0.5                                    # chin tip moved up in x
    d = field(gonial_angle=-0.03)
    assert at(d, 58)[1] < -0.3                                     # gonion up (softer angle)
    d = field(chin_width=-0.03)
    assert at(d, 176)[0] * np.sign(L[176, 0] - cx) < -0.2         # chin sides inward
    # a strong all-male-axes field still passes the Jacobian guard after scaling
    d = field(jaw_width=0.03)
    assert at(d, 58)[0] * np.sign(L[58, 0] - cx) > 0.3           # widening still works (capped side)
    d = field(eye_width=0.06, eye_opening=0.08)
    assert np.isfinite(d).all()
    d = field(jaw_width=-0.06, chin_length=-0.05, chin_tip_length=-0.04, chin_width=-0.05,
              gonial_angle=-0.05, brow_arch=-0.03, brow_eye_gap=0.04)
    assert np.isfinite(d).all()
    _, _, jm = D.scale_field_to_jac(d, size, min_jac=0.5)
    assert jm > 0.5


def test_male_natural_fields_realistic():
    """realism clip + Jacobian on 60 random male samples (same call as the dataset)."""
    g = G
    sp = pipeline_spec("male")
    prior = D.load_real_prior(gender="male")
    js = []
    for i in range(60):
        P = draw(sp, i, seed=23)
        d, rscale, _ = D.build_and_clip_grouped(g, P, L, 512, 256, 0.5, 2.75, prior=prior)
        assert np.isfinite(d).all()
        _, _, jm = D.scale_field_to_jac(d, 512, min_jac=0.5)
        js.append(jm)
    assert min(js) >= 0.5 - 1e-6, min(js)


def _field(**amts):
    P = {k: 0.0 for k in pipeline_spec("male")}
    P.update(gender="male", forehead_profile="shift")
    P.update(amts)
    return D.build_field(G, P, SIZE, SIZE // 2, 0.5).astype(np.float64)


def _at(d, pts):
    return D.sample_field(d.astype(np.float32), np.asarray(pts, np.float64).reshape(-1, 2), SIZE)


def test_female_and_all_have_no_male_axes():
    for g in ("female", "all"):
        sp = pipeline_spec(g)
        assert not any(k in sp for k in NEW), g
        assert sp["forehead_height"].get("profile") == "shift", g
        assert sp["eye_distance"]["mode"] == "pos", g
        P = draw(sp, 3, seed=1, gender=g if g != "all" else "")
        assert P.get("forehead_profile") == "shift" and not any(k in P for k in NEW)
    assert not any(k in D.DEFAULT_SPEC for k in NEW)


def test_male_spec_new_axes():
    sp = pipeline_spec("male")
    for k, v in D.MALE_EXTRA_AXES.items():
        for kk, vv in v.items():
            assert sp[k][kk] == vv, (k, kk)
    assert sp["forehead_height"]["profile"] == "shift"
    assert sp["eye_distance"]["mode"] == "bias_pos" and sp["eye_distance"]["narrow_frac"] == 0.35
    assert D.spec_for_gender("male", sp) == sp                     # idempotent (pipeline re-applies it)
    assert list(sp)[-3:] == list(D.MALE_EXTRA_AXES)                  # appended at the end
    assert D.axis_sample_max("jaw_rounding", sp) == (0.0, D.JAW_ROUND_AMT_MAX)
    lo, hi = D.axis_sample_max("hairline_recede", sp)
    assert lo == 0.0 and abs(hi - 0.069) < 1e-6
    lo, hi = D.axis_sample_max("jowl_sag", sp)
    assert lo == 0.0 and abs(hi - 0.04485) < 1e-6
    lo, hi = D.axis_sample_max("eye_distance", sp)
    assert lo < 0 < hi and abs(lo + hi) < 1e-9                      # close-set max == wide-set max


def test_male_rates_and_conflicts():
    sp = pipeline_spec("male")
    n = 8000
    on = {k: 0 for k in NEW + ("eye_distance",)}
    close = 0
    for i in range(n):
        P = draw(sp, i, seed=41)
        jr = float(P.get("jaw_rounding") or 0)
        assert 0.0 <= jr <= D.JAW_ROUND_AMT_MAX
        if jr > 0:
            assert float(P.get("flat_jawline") or 0) == 0.0          # never stacked with the boxy axis
            assert float(P.get("gonial_angle") or 0) <= 0.0           # no squarer gonion on a rounded jaw
            assert "jaw_rounding" in P["active"]
        else:
            assert "jaw_rounding" not in P["active"]
        for k in on:
            on[k] += float(P.get(k) or 0) != 0
        close += float(P.get("eye_distance") or 0) < 0
        assert float(P.get("hairline_recede") or 0) >= 0 and float(P.get("jowl_sag") or 0) >= 0
        assert P.get("forehead_profile") == "shift"
    want = dict(jaw_rounding=0.35 * (1 - 0.15 * 0.7), hairline_recede=0.35, jowl_sag=0.25,
                eye_distance=float(sp["eye_distance"]["p"]))
    for k, p in want.items():
        tol = 4.5 * (p * (1 - p) / n) ** 0.5 + 1e-3
        assert abs(on[k] / n - p) <= tol, (k, on[k] / n, p)
    share = close / on["eye_distance"]
    assert 0.30 < share < 0.40, share


def _hair_y(x):
    H = forehead_points(L, 0.5)
    o = np.argsort(H[:, 0])
    return float(np.interp(x, H[o, 0], H[o, 1]))


def test_forehead_shift_profile_moves_hair_not_squeeze():
    h = 0.12648                                                       # dataset max
    fw = G["fw"]
    P = {k: 0.0 for k in pipeline_spec("male")}
    P.update(gender="male", forehead_height=h)
    band = D.build_field(G, dict(P), SIZE, SIZE // 2, 0.5)
    shift = D.build_field(G, dict(P, forehead_profile="shift"), SIZE, SIZE // 2, 0.5)
    cx = G["cx"]
    top = np.array([[cx, _hair_y(cx) - 0.15 * fw]])                    # inside the hair, 0.15 fw above
    brow = np.array([[cx, L[GROUPS["right_brow"], 1].mean()]])
    assert _at(shift, top)[0, 1] < -0.95 * h * fw                     # hair moves with the hairline
    assert _at(band, top)[0, 1] > -0.2 * h * fw                       # band profile: hair is pinned
    assert abs(_at(shift, brow)[0, 1]) < 0.05 * h * fw                # brows stay
    _, s_band, _ = D.scale_field_to_jac(band, SIZE, min_jac=0.5)
    _, s_shift, j_shift = D.scale_field_to_jac(shift, SIZE, min_jac=0.5)
    assert s_shift == 1.0 and j_shift > 0.75                          # full amount survives the guard
    assert s_band < 0.5                                                # (band profile loses > half)
    # forehead_width unchanged by the profile
    Q = dict(P, forehead_height=0.0, forehead_width=0.05)
    a = D.build_field(G, Q, SIZE, SIZE // 2, 0.5)
    b = D.build_field(G, dict(Q, forehead_profile="shift"), SIZE, SIZE // 2, 0.5)
    assert np.array_equal(a, b)


def test_hairline_recede_is_m_shaped():
    amt = 0.069
    fw = G["fw"]
    d = _field(hairline_recede=amt)
    xt_r = 0.5 * (L[54, 0] + L[103, 0])
    xt_l = 0.5 * (L[284, 0] + L[332, 0])
    for xt in (xt_r, xt_l):
        v = _at(d, [[xt, _hair_y(xt) - 0.02 * fw]])[0]
        assert v[1] < -0.9 * amt * fw and abs(v[0]) < 1e-6           # temple hairline up
    c = _at(d, [[G["cx"], _hair_y(G["cx"])]])[0]
    assert abs(c[1]) < 0.12 * amt * fw                                 # central hairline stays -> M
    eyes = _at(d, L[GROUPS["right_eye"] + GROUPS["left_eye"]])
    assert np.abs(eyes).max() < 0.02 * amt * fw
    assert D.scale_field_to_jac(d, SIZE, min_jac=0.5)[1] == 1.0


def test_jaw_rounding_moves_contour_toward_arc():
    ids, tg = D._jaw_round_targets(G)
    assert len(ids) >= 12
    before = np.linalg.norm(tg - L[ids], axis=1)
    d = _field(jaw_rounding=1.0)
    moved = L[ids] + _at(d, L[ids])
    after = np.linalg.norm(tg - moved, axis=1)
    big = before > 1.0
    assert big.sum() >= 4
    assert np.all(after[big] < 0.75 * before[big]), (before, after)
    fixed = [132, 361, IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["SUBNASALE"], IDX["R_EAR"], IDX["L_EAR"]]
    assert np.abs(_at(d, L[fixed])).max() < 1.0                       # anchors stay (< 1 px)
    # adaptive: a squarer jaw (gonion region pushed out) gets pulled in more than the template
    L2 = L.copy()
    for i, s in ((58, -1), (172, -1), (288, 1), (397, 1)):
        L2[i, 0] += s * 0.03 * G["fw"]
    G2 = D.face_geometry(L2)
    P = {k: 0.0 for k in pipeline_spec("male")}
    P.update(gender="male", jaw_rounding=1.0)
    d2 = D.build_field(G2, P, SIZE, SIZE // 2, 0.5)
    v = D.sample_field(d2, L2[[58, 288]], SIZE)
    v0 = _at(d, L[[58, 288]])
    assert v[0, 0] > 0.005 * G["fw"] and v[1, 0] < -0.005 * G["fw"]  # squared gonions move inward
    assert v[0, 0] - v0[0, 0] > 0.015 * G["fw"] and v0[1, 0] - v[1, 0] > 0.015 * G["fw"]
    assert D.scale_field_to_jac(d, SIZE, min_jac=0.5)[1] == 1.0


def test_jowl_sag_direction():
    amt = 0.04485
    fw = G["fw"]
    d = _field(jowl_sag=amt)
    v = _at(d, L[[150, 379, 152, 61, 291]])
    cx = G["cx"]
    assert v[0, 1] > 0.6 * amt * fw and v[1, 1] > 0.6 * amt * fw      # lateral jaw body drops
    assert v[0, 0] < 0 < v[1, 0]                                      # and flares outward
    assert v[2, 1] < 0.4 * v[0, 1]                                    # chin tip barely moves
    assert np.abs(v[3:]).max() < 0.15 * amt * fw                      # mouth corners anchored
    assert D.scale_field_to_jac(d, SIZE, min_jac=0.5)[1] == 1.0


def test_all_new_axes_together_at_max_fold_free():
    d = _field(jaw_rounding=1.0, hairline_recede=0.069, jowl_sag=0.04485, forehead_height=0.12648,
               double_chin=0.05513, gonial_angle=-0.01656, eye_distance=-0.0193)
    assert np.isfinite(d).all()
    _, s, jm = D.scale_field_to_jac(d, SIZE, min_jac=0.5)
    assert s == 1.0 and jm > 0.5, (s, jm)


def test_male_natural_with_new_axes_realistic():
    sp = pipeline_spec("male")
    prior = D.load_real_prior(gender="male")
    seen = set()
    for i in range(40):
        P = draw(sp, i, seed=77)
        seen |= {k for k in NEW if float(P.get(k) or 0) > 0}
        d, _, _ = D.build_and_clip_grouped(G, P, L, SIZE, SIZE // 2, 0.5, 2.75, prior=prior)
        assert np.isfinite(d).all()
        assert D.scale_field_to_jac(d, SIZE, min_jac=0.5)[2] >= 0.5 - 1e-6
    assert seen == set(NEW), seen


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
