"""v8.4m: male distortion spec (separate male model). python tests/test_v84m_male.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from fdlib import distortions as D

# v8.4y female spec_for_gender behaviour, frozen (must stay byte-identical)
_FEMALE_V84Y = {"brow_eye_gap": dict(mode="neg", p=0.40, sigma=0.024),
                "chin_length": dict(mode="pos"),
                "chin_width": dict(mode="pos", p=0.42, sigma=0.030)}
TWO_SIDED = ("face_width", "jaw_width", "chin_width", "gonial_angle", "chin_length", "chin_tip_length",
             "lower_face_scale", "face_length", "eye_width", "eye_opening")


def pipeline_spec(gender, flatjaw_prob=0.28):
    """Same order as generate_dataset.py + pipeline.py (spec_for_gender applied again per job)."""
    spec = D.spec_for_gender(gender, D.DEFAULT_SPEC)
    spec = D.spec_for_preset("natural", spec)
    for k, m in D.UPDATE3_LOCKS.items():
        spec[k] = dict(spec[k], mode=m)
    return D.spec_for_gender(gender, spec)


def draw(spec, i, seed=0, gender="male"):
    rng = np.random.default_rng([seed, i])
    sev = D.parse_severity("natural")(rng)
    return D.sample_params(rng, spec, sev, 1.0, sample_all=True, sigma_scale=0.30, gender=gender,
                           force_sign=dict(D.UPDATE3_LOCKS))


def test_female_spec_unchanged():
    base = D.spec_for_preset("natural", D.DEFAULT_SPEC)
    want = {k: dict(v) for k, v in base.items()}
    for k, u in _FEMALE_V84Y.items():
        want[k].update(u)
    for k, u in D.FEMALE_U14_OVERRIDES.items():   # u14: female two-sided chin / nose / width
        want[k].update(u)
    for k, u in list(D.FEMALE_U15_OVERRIDES.items()) + [(k, v) for k, v in D.FEMALE_U15_EYE_REVERSE_DEFAULTS.items() if not (D.DEFAULT_SPEC.get(k) or {}).get("reverse_frac")]:   # u15
        want[k].update(u)
    assert D.spec_for_gender("female", base) == want
    sp = pipeline_spec("female", flatjaw_prob=0.28)
    assert sp["flat_jawline"]["p"] == 0.28 and "gender_locked" not in sp["flat_jawline"]
    assert pipeline_spec("female", flatjaw_prob=0.5)["flat_jawline"]["p"] == 0.5   # flag still works
    assert all("gender_locked" not in v for v in sp.values())


def test_male_spec_values():
    sp = pipeline_spec("male")
    for k, o in D.MALE_SPEC_OVERRIDES.items():
        for kk, v in o.items():
            assert sp[k][kk] == v, (k, kk, sp[k][kk], v)
    assert sp["flat_jawline"]["p"] == 0.15
    # two-sided: both signs reachable (same max, Sky t232u)
    for k in ("face_width", "jaw_width", "chin_width", "gonial_angle", "chin_length", "lower_face_scale"):
        lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
        assert lo < 0 < hi, (k, lo, hi)
    for k in ("eye_width", "eye_opening"):                                 # enlargement possible, capped
        lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
        mrs = float(D.MALE_SPEC_OVERRIDES[k]["reverse_scale"])
        assert lo < 0 < hi <= (mrs + 0.01) * abs(lo), (k, lo, hi)
    # u15: female eye axes are two-sided too (lock_exempt); reverse size = the file's own value
    fem = pipeline_spec("female")
    for k in ("eye_width", "eye_opening"):
        lo, hi = D.axis_sample_max(k, fem, force_sign=dict(D.UPDATE3_LOCKS))
        frs = float(fem[k]["reverse_scale"])
        assert lo < 0 < hi and abs(hi - frs * abs(lo)) <= 0.01 * abs(lo) + 1e-6, (k, lo, hi, frs)
    # everything not listed in MALE_SPEC_OVERRIDES is the shared female-tuned spec
    shared = (set(sp) - set(D.MALE_SPEC_OVERRIDES) - set(D.MALE_EXTRA_AXES)
              - {"brow_eye_gap", "chin_length", "chin_width"})
    allsp = pipeline_spec("all")
    for k in shared:
        if k in D.FEMALE_U14_OVERRIDES or k in D.FEMALE_U15_OVERRIDES:   # u14/u15 female-only change
            assert sp[k] == allsp[k], k
        else:
            assert sp[k] == fem[k], k
    for k in ("nostril_width", "nose_tip_width", "nose_bridge_width", "nose_deviate", "nose_length",
              "midface_length", "cheek_puff", "double_chin", "eye_asym_scale"):
        assert k in shared, k
    # v8.4m3: forehead_height keeps the female p / sigma / tail; only the profile differs
    # Sky 2026-12-08 hand edit: female forehead_height p0.50/σ0.065 (profile shift); male keeps σ0.078
    assert {k: v for k, v in sp["forehead_height"].items() if k not in ("profile", "sigma")} == \
        {k: v for k, v in fem["forehead_height"].items() if k not in ("profile", "sigma")}
    assert sp["forehead_height"]["sigma"] == 0.078


def test_male_samples_directions_and_rates():
    sp = pipeline_spec("male")
    n = 12000
    on = {k: 0 for k in sp}
    pos = {k: [] for k in TWO_SIDED}
    neg = {k: [] for k in TWO_SIDED}
    for i in range(n):
        P = draw(sp, i, seed=21)
        assert float(P["flat_jawline"]) >= 0.0
        assert float(P["brow_eye_gap"]) >= 0.0 and float(P["brow_arch"]) <= 0.0
        assert float(P["nostril_width"]) >= 0.0 and float(P["eye_asym_scale"]) <= 0.0   # locks kept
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
        if k == "jaw_rounding":     # v8.4m3: dropped when flat_jawline is on (tests/test_v84m3_male.py)
            p = p * (1.0 - float(sp["flat_jawline"]["p"]))
        tol = 4.5 * (max(p * (1 - p), 1e-4) / n) ** 0.5 + 1e-3
        assert abs(on[k] / n - p) <= tol, (k, p, on[k] / n)
    for k in TWO_SIDED:
        assert len(pos[k]) > 50 and len(neg[k]) > 50, (k, len(pos[k]), len(neg[k]))
    for k in ("eye_width", "eye_opening"):
        lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
        assert max(pos[k]) <= hi + 1e-9 and max(neg[k]) <= -lo + 1e-9, (k, max(pos[k]), hi, max(neg[k]), lo)
        assert np.mean(pos[k]) < 0.7 * np.mean(neg[k]) and len(pos[k]) < 0.5 * len(neg[k]), k
    jw = len(neg["jaw_width"]) / (len(neg["jaw_width"]) + len(pos["jaw_width"]))
    assert 0.45 < jw < 0.55, jw


def test_female_samples_unchanged():
    """female draws are identical to a spec without any v8.4m keys (no extra rng use)."""
    fem = pipeline_spec("female")
    for i in range(300):
        P = draw(fem, i, seed=31, gender="female")
        # u15: female eye_width / eye_opening are lock_exempt (capped enlargement, like male)
        for k in ("eye_width", "eye_opening"):
            lo, hi = D.axis_sample_max(k, fem, force_sign=dict(D.UPDATE3_LOCKS))
            assert lo - 1e-9 <= float(P[k]) <= hi + 1e-9, (k, P[k], lo, hi)
        # u14: female nostril_width is lock_exempt (two-sided); u15 adds the eyes; other locks stay
        assert P["force_sign"] == {k: v for k, v in D.UPDATE3_LOCKS.items()
                                   if k not in ("nostril_width", "eye_width", "eye_opening")}


def test_male_field_narrows_jaw_and_shortens_chin():
    L = np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2]
    g = D.face_geometry(L)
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
    L = np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2]
    g = D.face_geometry(L)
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


def test_version():
    assert D.DATASET_VERSION == "v8.4m3u15"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
