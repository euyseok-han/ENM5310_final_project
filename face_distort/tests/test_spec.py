"""Final distortion spec: female / male values, two-sided axes, chin realism stats.
python tests/test_spec.py      (or: python -m pytest tests/test_spec.py)"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fdlib import distortions as D
from fdlib.landmarks import IDX
from common import dataset_spec, draw, mesh2d

SIZE, G = 512, 256
L = mesh2d()
REV = ("chin_width", "chin_length", "chin_tip_length", "lower_face_scale",
       "nostril_width", "nose_tip_width", "nose_bridge_width", "nose_length")


def test_version():
    assert D.DATASET_VERSION == "1.0"


def test_no_override_layers_left():
    for name in ("UPDATE3_LOCKS", "FEMALE_U14_OVERRIDES", "FEMALE_U15_OVERRIDES", "MILD_SPEC",
                 "NATURAL_SPEC_TWEAKS", "spec_for_preset", "apply_flatjaw_overrides", "apply_wh_overrides"):
        assert not hasattr(D, name), name
    assert all("lock_exempt" not in v and "force_sign" not in v for v in D.DEFAULT_SPEC.values())
    import inspect
    assert "force_sign" not in inspect.signature(D.sample_params).parameters


def test_female_spec_is_default_spec():
    f = dataset_spec("female")
    assert f == D.DEFAULT_SPEC and dataset_spec("all") == D.DEFAULT_SPEC
    f["chin_length"]["p"] = 0.99                                   # a copy, DEFAULT_SPEC untouched
    assert D.DEFAULT_SPEC["chin_length"]["p"] == 0.40
    assert not any(k in D.DEFAULT_SPEC for k in D.MALE_EXTRA_AXES)


def test_female_values():
    s = D.DEFAULT_SPEC
    for k in ("chin_length", "chin_tip_length"):
        assert s[k] == dict(p=0.40, sigma=0.1, mode="pos", reverse_frac=0.25, reverse_scale=0.5), k
    assert s["eye_width"] == dict(p=0.5, sigma=0.6, mode="neg", reverse_frac=0.25, reverse_scale=0.5)
    assert s["eye_opening"] == dict(p=0.7, sigma=0.4, mode="neg", reverse_frac=0.25, reverse_scale=0.5)
    for k in ("mouth_tilt", "mouth_shift", "upper_lip_asym"):
        assert s[k]["sigma"] == 0.05, k
    assert s["jaw_width"]["p"] == 0.50 and s["chin_protrusion"]["sigma"] == 0.1
    assert (s["flat_jawline"]["p"], s["flat_jawline"]["sigma"]) == (0.33, 0.5)
    for k in ("flat_jawline", "mouth_corner_droop"):             # one-sided (no reverse)
        assert "reverse_frac" not in s[k] and "reverse_scale" not in s[k], k
    assert s["chin_width"]["p"] == 0.42 and s["brow_eye_gap"] == dict(p=0.4, sigma=0.06, mode="neg", reverse_frac=0.25, reverse_scale=0.5)
    assert s["face_width"]["narrow_frac"] == 0.15 and s["cheek_width"]["narrow_frac"] == 0.15
    assert s["jaw_width"] == dict(p=0.50, sigma=0.038, mode="bias_pos", narrow_frac=0.15)
    assert s["eye_distance"]["p"] == 0.0                                       # off for female
    assert s["face_lf_warp"]["p"] == 0.0 and s["ordinary_dev"]["sigma"] == 0.22
    assert (s["eye_vertical"]["p"], s["eye_vertical"]["sigma"], s["eye_vertical"]["mode"]) == (0.35, 0.08, "signed")
    fh = s["forehead_height"]
    assert (fh["p"], fh["sigma"], fh.get("profile")) == (0.50, 0.07, "shift")


ASYM = ("chin_width", "lower_face_scale", "nostril_width", "nose_tip_width", "nose_bridge_width",
        "nose_length", "eye_distance", "eye_tilt", "nose_vertical", "midface_length",
        "philtrum_length", "cheek_drop", "cheekbone_pointed", "face_length",
        "chin_length", "chin_tip_length")                                     # reverse 0.25 / 0.5
SAME = ()                                                                     # (none kept at 0.40 / 1.0)
LIPS = ("lips_thin", "upper_lip_thin", "lower_lip_thin", "mouth_width")       # reverse 0.20 / 0.5


def _ugly_max_without_reverse(sp, k):
    one = {kk: v for kk, v in sp[k].items() if kk not in ("reverse_frac", "reverse_scale")}
    return D.axis_sample_max(k, dict(sp, **{k: one}))


def test_female_two_sided_axes():
    sp = dataset_spec("female")
    for k in SAME:
        assert sp[k]["mode"] == "pos" and (sp[k]["reverse_frac"], sp[k]["reverse_scale"]) == (0.40, 1.0), k
        lo, hi = D.axis_sample_max(k, sp)
        lo1, hi1 = _ugly_max_without_reverse(sp, k)
        assert lo1 == 0.0 and hi == hi1 > 0 and abs(lo + hi) < 1e-9, (k, lo, hi, hi1)   # ugly max kept
    for k in ASYM:
        assert (sp[k]["reverse_frac"], sp[k]["reverse_scale"]) == (0.25, 0.5), k
        if k == "face_length":
            continue        # wh_couple reports both sides anyway; checked on draws below
        lo, hi = D.axis_sample_max(k, sp)
        lo1, hi1 = _ugly_max_without_reverse(sp, k)
        assert lo1 == 0.0 and hi == hi1 > 0 and abs(lo + 0.5 * hi) < 1e-5, (k, lo, hi, hi1)  # reverse max = 0.5x
    # face_length: reversed draws reach 0.5x the longest (non-reversed) draw
    fl = [draw(sp, i, seed=11) for i in range(3000)]
    rev = [-float(P["face_length"]) for P in fl if "face_length" in P["reversed"]]
    non = [float(P["face_length"]) for P in fl if "face_length" not in P["reversed"] and P["face_length"] > 0]
    assert rev and non and abs(max(rev) / max(non) - 0.5) < 0.08, (max(rev), max(non))
    for k in ("eye_width", "eye_opening", "brow_eye_gap"):
        assert (sp[k]["reverse_frac"], sp[k]["reverse_scale"]) == (0.25, 0.5), k
        lo, hi = D.axis_sample_max(k, sp)
        assert lo < 0 < hi and abs(hi - 0.5 * abs(lo)) < 1e-5, (k, lo, hi)   # enlarge max = 0.5x shrink max
    for k in LIPS:
        assert (sp[k]["reverse_frac"], sp[k]["reverse_scale"]) == (0.20, 0.5), k
        lo, hi = D.axis_sample_max(k, sp)
        if sp[k]["mode"] == "neg":                                   # mouth_width: narrow lo, wider hi
            assert lo < 0 < hi and abs(hi - 0.5 * abs(lo)) < 1e-5, (k, lo, hi)
        else:                                                        # lips: thin hi, thicker lo
            assert lo < 0 < hi and abs(lo + 0.5 * hi) < 1e-5, (k, lo, hi)


def test_female_reverse_rates():
    sp = dataset_spec("female")
    n = 5000
    keys = SAME + ASYM + LIPS + ("eye_width", "eye_opening", "brow_eye_gap", "face_width", "cheek_width")
    keys = tuple(k for k in keys if k != "eye_distance")                      # off for female (p=0)
    cnt = {k: [0, 0] for k in keys}
    for i in range(n):
        P = draw(sp, i, seed=11)
        for k in keys:
            v = float(P[k])
            cnt[k][0] += v > 0
            cnt[k][1] += v < 0
    for k, (p, ng) in cnt.items():
        # reverse side = opposite of the axis mode's ugly direction (neg mode: ugly is negative)
        if k == "face_length":      # wide_short coupling also makes face_length negative
            rev = sum("face_length" in draw(sp, i, seed=11)["reversed"] for i in range(n)) / max(p + ng, 1)
        else:
            rev = (p if sp[k].get("mode") == "neg" else ng) / max(p + ng, 1)
        if k in SAME:
            want = 0.40
        elif k in ("face_width", "cheek_width"):   # narrow_frac 0.15
            want = 0.15
        elif k in LIPS:
            want = 0.20
        else:
            want = 0.25
        assert abs(rev - want) < 0.05, (k, rev, want, p, ng)


def test_male_spec():
    m, f = dataset_spec("male"), dataset_spec("female")
    assert D.spec_for_gender("male", m) == m                           # idempotent
    assert list(m)[-len(D.MALE_EXTRA_AXES):] == list(D.MALE_EXTRA_AXES)
    for k, o in D.MALE_SPEC_OVERRIDES.items():
        for kk, v in o.items():
            if v is None:
                assert kk not in m[k], (k, kk)
            else:
                assert m[k][kk] == v, (k, kk, m[k][kk], v)
    for k in set(m) - set(D.MALE_SPEC_OVERRIDES) - set(D.MALE_EXTRA_AXES):
        assert m[k] == f[k], k                                         # shared axes = female values
    assert m["flat_jawline"]["p"] == 0.15 and m["flat_jawline"]["sigma"] == 0.5
    for k in ("flat_jawline", "mouth_corner_droop"):             # one-sided after the male merge too
        assert "reverse_frac" not in m[k] and "reverse_scale" not in m[k], k
        assert D.axis_sample_max(k, m)[0] == 0.0, k
    assert m["forehead_height"]["sigma"] == 0.078
    for k in ("nostril_width", "nose_length", "nose_tip_width", "nose_bridge_width"):
        assert D.axis_sample_max(k, m)[0] == 0.0, k                     # male: one-sided nose
    for k in ("face_width", "jaw_width", "chin_width", "gonial_angle", "chin_length", "lower_face_scale"):
        lo, hi = D.axis_sample_max(k, m)
        assert lo < 0 < hi, (k, lo, hi)
    for k in ("eye_width", "eye_opening"):
        lo, hi = D.axis_sample_max(k, m)
        assert lo < 0 < hi <= 0.56 * abs(lo), (k, lo, hi)              # male: enlargement capped


def _chin_dy(P, gender="female"):
    g = D.face_geometry(L)
    prior = D.load_real_prior(gender=gender)
    d, rs, _ = D.build_and_clip_grouped(g, P, L, SIZE, G, 0.5, 2.75, prior=prior)
    d, _, _ = D.scale_field_to_jac(d, SIZE, 0.5)
    lm = L + D.sample_field(d, L, SIZE)
    return float(lm[IDX["CHIN"], 1] - L[IDX["CHIN"], 1]), rs


def test_chin_length_visible_both_ways():
    sp = dataset_spec("female")
    for k in ("chin_length", "chin_tip_length"):
        lo, hi = D.axis_sample_max(k, sp)
        for v, sgn in ((hi, 1), (lo, -1)):
            P = {kk: 0.0 for kk in sp}
            P.update({k: v, "active": [k], "gender": "female"})
            dy, rs = _chin_dy(P)
            assert sgn * dy > 5.0 and rs > 0.99, (k, v, dy, rs)        # not eaten by the realism clip


def test_female_chin_stats_only_for_female_prior():
    g = D.face_geometry(L)
    pf = dict(D.load_real_prior(gender="female") or {})
    pm = dict(pf, _gender="male")
    _, df = D.feature_zmax(g, prior=pf)
    _, dm = D.feature_zmax(g, prior=pm)
    assert df["chin_jut"] < 2.0 and df["chin_tip"] < 2.0, df          # real mesh is an ordinary face
    assert dm["chin_jut"] > 5.0 and dm["chin_tip"] > 5.0, dm          # male keeps the generic stats


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
