"""Sparse samples (1-3 axes) and the continuous strength scale.
python tests/test_sparse.py      (or: python -m pytest tests/test_sparse.py)"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fdlib import distortions as D
from common import dataset_spec, draw, mesh2d

GLOBAL_KEYS = ("morph_deltas",)


def _nonzero(P, spec):
    return [k for k in spec if abs(float(P.get(k) or 0.0)) > 1e-12]


def test_constants_are_sane():
    assert 0.0 < D.SPARSE_FRAC < 1.0 and D.SPARSE_N == (1, 3)
    assert D.STRENGTH_MODE in ("continuous", "tiers")
    lo, hi = D.STRENGTH_RANGE
    assert 0.0 < lo < D.STRENGTH_ASYM_MIN < hi
    assert [n for n, _ in D.STRENGTH_BUCKETS] == list(D.TIER_NAMES)
    assert all(k in dataset_spec("female") for k in D.SPARSE_EXCLUDE_AXES)


def test_off_by_default_and_stream_unchanged():
    sp = dataset_spec("female")
    for i in range(200):
        a = draw(sp, i, seed=3)
        b = draw(sp, i, seed=3, sparse_frac=0.0)
        assert a == b and "sparse" not in a
    # sparse_frac=0 consumes no random numbers: the next draw from the same stream is identical
    r1, r2 = np.random.default_rng([9, 9]), np.random.default_rng([9, 9])
    D.sample_params(r1, sp, 1.0, 1.0, sample_all=True, sigma_scale=0.3)
    D.sample_params(r2, sp, 1.0, 1.0, sample_all=True, sigma_scale=0.3, sparse_frac=0.0)
    assert r1.random() == r2.random()


def test_sparse_fraction_and_axis_count():
    for gender in ("female", "male"):
        sp = dataset_spec(gender)
        n = 6000
        flags, counts = [], []
        for i in range(n):
            P = draw(sp, i, seed=5, gender=gender, sparse_frac=D.SPARSE_FRAC)
            if P.get("sparse"):
                flags.append(P)
                counts.append(len(_nonzero(P, sp)))
        frac = len(flags) / n
        assert abs(frac - D.SPARSE_FRAC) < 4.5 * (D.SPARSE_FRAC * (1 - D.SPARSE_FRAC) / n) ** 0.5, (gender, frac)
        counts = np.array(counts)
        assert counts.min() >= 1 and counts.max() <= D.SPARSE_N[1], (gender, counts.min(), counts.max())
        for c in range(D.SPARSE_N[0], D.SPARSE_N[1] + 1):      # roughly uniform (a few lose an axis to a 0 value)
            assert 0.25 < (counts == c).mean() < 0.45, (gender, c, (counts == c).mean())


def test_sparse_samples_are_isolated():
    for gender in ("female", "male"):
        sp = dataset_spec(gender)
        seen = 0
        for i in range(3000):
            P = draw(sp, i, seed=6, gender=gender, sparse_frac=D.SPARSE_FRAC)
            if not P.get("sparse"):
                continue
            seen += 1
            nz = _nonzero(P, sp)
            assert set(nz) <= set(P["active"]) and set(P["active"]) <= set(nz), (P["active"], nz)
            assert "region_morph" not in P["active"] and not P.get("morph_deltas")
            assert P["ordinary_pca"] == [0.0, 0.0, 0.0] and P["face_aspect_mode"] == "none"
            for k in D.SPARSE_EXCLUDE_AXES:
                assert float(P.get(k) or 0) == 0.0 and k not in P["active"], k
            assert (P.get("width_asym_tier") or "none") == "none" and P["width_asym"] == 0.0
            assert all(float(sp[k]["p"]) > 0 for k in P["active"])
        assert seen > 500


def test_sparse_picks_follow_p_and_include_special_axes():
    sp = dataset_spec("male")
    cnt = {k: 0 for k in sp}
    for i in range(8000):
        P = draw(sp, i, seed=7, gender="male", sparse_frac=1.0)
        for k in P["active"]:
            cnt[k] += 1
    tot = sum(cnt.values())
    psum = sum(float(s["p"]) for k, s in sp.items() if k not in D.SPARSE_EXCLUDE_AXES)
    assert cnt["flat_jawline"] > 0 and cnt["jaw_rounding"] > 0 and cnt["hairline_recede"] > 0 and cnt["jowl_sag"] > 0
    assert cnt["face_lf_warp"] == 0 and cnt["eye_size"] == 0 and cnt["ordinary_dev"] == 0
    assert cnt["face_width"] > 1.8 * cnt["face_asymmetry"]
    for k in ("face_width", "jaw_rounding", "eye_tilt"):        # share ~ p / sum(p) (weighted, w/o replacement)
        want = float(sp[k]["p"]) / psum
        assert 0.6 * want < cnt[k] / tot < 1.5 * want, (k, cnt[k] / tot, want)
    flat = [draw(sp, i, seed=8, gender="male", sparse_frac=1.0) for i in range(4000)]
    vals = [float(P["flat_jawline"]) for P in flat if "flat_jawline" in P["active"]]
    assert vals and all(0 < v <= D.FLAT_JAW_AMT_MAX + 1e-9 for v in vals)


def test_sparse_n_override_and_p_scale():
    sp = dataset_spec("female")
    for i in range(200):
        P = D.sample_params(np.random.default_rng([2, i]), sp, 1.0, 1.0, sample_all=True,
                            sigma_scale=0.3, gender="female", sparse_frac=1.0, sparse_n=(2, 2))
        assert 1 <= len(P["active"]) <= 2 and P.get("sparse")
    P = D.sample_params(np.random.default_rng(0), sp, 1.0, 1.0, sample_all=False, gender="female",
                        sparse_frac=1.0)
    assert "sparse" not in P                                   # only the sample_all (natural) sampler


def test_sparse_fields_build_and_stay_realistic():
    L = mesh2d()
    g = D.face_geometry(L)
    size, G = 512, 256
    for gender in ("female", "male"):
        sp = dataset_spec(gender)
        prior = D.load_real_prior(gender=gender)
        n = 0
        for i in range(400):
            P = draw(sp, i, seed=9, gender=gender, sparse_frac=1.0)
            d, rs, info = D.build_and_clip_grouped(g, P, L, size, G, 0.5, 2.75, prior=prior)
            d, fs, jm = D.scale_field_to_jac(d, size, 0.5)
            assert np.isfinite(d).all() and jm > 0.5 and np.abs(d).max() > 0, (gender, i, P["active"])
            n += 1
        assert n == 400


def test_continuous_strength_distribution():
    rng = np.random.default_rng(1)
    lo, hi = D.STRENGTH_RANGE
    xs = np.array([D.sample_strength_scale(rng)[1] for _ in range(40000)])
    assert xs.min() >= lo and xs.max() <= hi
    edges = np.linspace(lo, hi, 11)
    h, _ = np.histogram(xs, bins=edges)
    pw = float(D.STRENGTH_POWER)
    # scale = lo + (hi-lo)*u**pw, so P(scale <= e) = ((e-lo)/(hi-lo))**(1/pw)
    cdf = ((edges - lo) / (hi - lo)) ** (1.0 / pw)
    assert (np.abs(h / len(xs) - np.diff(cdf)) < 0.012).all(), (h, np.diff(cdf))
    assert abs(xs.mean() - (lo + (hi - lo) / (1.0 + pw))) < 0.01
    # asymmetric-width samples never go below STRENGTH_ASYM_MIN
    ys = np.array([D.sample_strength_scale(rng, asym=True)[1] for _ in range(20000)])
    assert ys.min() >= D.STRENGTH_ASYM_MIN and ys.max() <= hi
    # names follow the bucket edges; a forced bucket stays inside it
    for _ in range(2000):
        name, s = D.sample_strength_scale(rng)
        assert name == D.strength_bucket(s)
    edges = [lo] + [e for _, e in D.STRENGTH_BUCKETS if e is not None] + [hi]
    for i, (name, _) in enumerate(D.STRENGTH_BUCKETS):
        for _ in range(300):
            n2, s = D.sample_strength_scale(rng, bucket=name)
            assert n2 == name and edges[i] - 1e-9 <= s <= edges[i + 1] + 1e-9, (name, s)
    assert D.strength_bucket(0.39) == "almost" and D.strength_bucket(0.40) == "slight"
    assert D.strength_bucket(0.84) == "slight" and D.strength_bucket(0.85) == "strong"


def test_strength_power_skews_high():
    old = D.STRENGTH_POWER
    try:
        D.STRENGTH_POWER = 0.5
        rng = np.random.default_rng(2)
        xs = np.array([D.sample_strength_scale(rng)[1] for _ in range(20000)])
        assert xs.mean() > (sum(D.STRENGTH_RANGE) / 2) + 0.05
    finally:
        D.STRENGTH_POWER = old


def test_tiers_mode_still_available():
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(3000):
        name, s = D.sample_severity_tier(rng)
        lo, hi = D.DEFAULT_TIER_SCALES[name]
        assert lo - 1e-9 <= s <= hi + 1e-9
        seen.add(name)
    assert seen == set(D.TIER_NAMES)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
    print("ALL OK")
