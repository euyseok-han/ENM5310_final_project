"""v8.3/v8.4 sampling + caps + per-axis Bernoulli on-rates (+ v8.4y far-side foreshortening).
python tests/test_v8_sampling.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from fdlib import distortions as D
from fdlib import western_pop as W


def make_spec():
    spec = D.spec_for_gender("female", D.spec_for_preset("natural", D.DEFAULT_SPEC))
    for k, m in D.UPDATE3_LOCKS.items():
        spec[k] = dict(spec[k], mode=m)
    return spec


SPEC, SEV = make_spec(), D.parse_severity("natural")


def draw(i, seed=0, severity=None, **kw):
    rng = np.random.default_rng([seed, i])
    sev = SEV(rng) if severity is None else float(severity)
    return D.sample_params(rng, SPEC, sev, 1.0, sample_all=True, sigma_scale=0.30, peak_active=4,
                           force_sign=dict(D.UPDATE3_LOCKS), **kw)


def test_deterministic():
    assert draw(123) == draw(123) and draw(123) != draw(124)


def test_caps_and_tiers():
    n = 20000
    Ps = [draw(i) for i in range(n)]
    none = [P for P in Ps if (P.get("width_asym_tier") or "none") == "none"]
    asym = [P for P in Ps if (P.get("width_asym_tier") or "none") != "none"]
    # v8.4: width is a Bernoulli axis (p=0.55); asym (18%) only exists inside width-on samples
    p_w = SPEC["face_width"]["p"]
    assert abs(len(asym) / n - 0.18 * p_w) < 0.012, len(asym) / n
    for P in none:
        assert abs(P["face_width"]) <= D.WIDTH_AMT_MAX + 1e-9, P["face_width"]
        assert P["width_asym_weak_mul"] == 1.0
    for P in asym:
        assert abs(P["face_width"]) <= D.WIDTH_ASYM_AMT_MAX + 1e-9, P["face_width"]
        assert abs(P["face_width"]) >= D.WIDTH_ASYM_MIN_AMT[0] - 1e-9
        lo, hi = D.WIDTH_ASYM_WEAK_MUL[P["width_asym_tier"]]
        assert lo - 1e-6 <= P["width_asym_weak_mul"] <= hi + 1e-6
    # extreme is rare among asym
    ext = sum(P["width_asym_tier"] == "extreme" for P in asym) / max(len(asym), 1)
    assert 0.04 <= ext <= 0.10, ext
    # limits helper matches cap
    lo, hi = D.face_width_sample_limits()
    assert hi == D.WIDTH_AMT_MAX and lo == -D.WIDTH_AMT_MAX
    a19 = D.isolate_face_width_amt()
    assert abs(a19 - D.PREVIEW_19_AMT) < 1e-6
    # v8.2/v8.3: dataset widen cap is 1.15x the 1.9 isolate preview (was 0.90x in v8.1)
    # WIDTH_AMT_MAX = round(1.15 * PREVIEW_19_AMT, 5) == 0.03618 (1.15*0.03146 = 0.036179)
    assert hi == D.WIDTH_AMT_MAX and abs(D.WIDTH_AMT_MAX - 0.03618) < 1e-9
    assert abs(D.WIDTH_AMT_MAX - 1.15 * a19) < 5e-6
    assert D.WIDTH_ASYM_AMT_MAX <= 0.90 * D.PREVIEW_19_ASYM_AMT + 1e-9
    assert abs(D.WIDTH_ASYM_AMT_MAX - 0.099) < 1e-9
    # v8.2 width behaviour frozen in DEFAULT_SPEC; u14 raises the FEMALE narrow share to 0.30
    assert D.DEFAULT_SPEC["face_width"]["narrow_frac"] == 0.12
    assert D.DEFAULT_SPEC["cheek_width"]["narrow_frac"] == 0.12
    assert SPEC["face_width"]["narrow_frac"] == D.FEMALE_U14_OVERRIDES["face_width"]["narrow_frac"]
    assert SPEC["cheek_width"]["narrow_frac"] == D.FEMALE_U14_OVERRIDES["cheek_width"]["narrow_frac"]
    assert D.DEFAULT_WIDTH_ASYM_TIER_PROBS == (0.50, 0.43, 0.07)


def test_mild_samples_still_exist():
    fw = np.array([draw(i)["face_width"] for i in range(8000)])
    fw = fw[fw != 0]
    # many width-on samples stay below the 1.9 preview amount (cap only hits the tail)
    assert (np.abs(fw) < 0.020).mean() > 0.3


def test_flat_jaw_cap():
    assert D.FLAT_JAW_AMT_MAX == D.WIDTH_AMT_MAX
    assert abs(D.FLAT_JAW_AMT_MAX - 0.03618) < 1e-9
    lo, hi = D.axis_sample_max("flat_jawline", SPEC, sigma_scale=0.30)
    assert lo == 0.0 and abs(hi - 0.03618) < 1e-9
    n = 20000
    vals = [float(draw(i, severity=1.15, seed=3)["flat_jawline"] or 0) for i in range(n)]
    assert max(vals) <= D.FLAT_JAW_AMT_MAX + 1e-9
    assert max(vals) >= D.FLAT_JAW_AMT_MAX - 1e-5  # the cap is actually hit
    # unclipped theoretical (sigma * 0.30 * 1.15 * 2) is 0.0552, above the cap
    sigma = float(SPEC["flat_jawline"]["sigma"])
    unclipped = 2.0 * sigma * 0.30 * 1.15
    assert unclipped > D.FLAT_JAW_AMT_MAX + 0.01


def test_morph_scale_and_face_w_cap():
    assert abs(D.effective_morph_scale(1.0) - 0.24) < 1e-12
    assert abs(D.effective_morph_scale(0.0)) < 1e-12
    maxima = D.morph_trait_maxima(morph_scale=1.0)
    # designed 0.24 * clip 1.8 * cv
    assert abs(maxima["face_w"] - 0.01512) < 1e-9
    assert maxima["face_w"] <= D.WIDTH_AMT_MAX + 1e-9
    # even a huge user scale cannot push morph face_w past WIDTH_AMT_MAX
    assert D.morph_trait_maxima(morph_scale=10.0)["face_w"] == D.WIDTH_AMT_MAX
    n = 15000
    face_w_abs = 0.0
    per = {t: 0.0 for t in W.POP_TRAITS}
    n_trait = {t: 0 for t in W.POP_TRAITS}
    for i in range(n):
        md = draw(i, seed=4).get("morph_deltas") or {}
        for t, v in md.items():
            av = abs(float(v))
            per[t] = max(per[t], av)
            n_trait[t] += 1
        if "face_w" in md:
            face_w_abs = max(face_w_abs, abs(float(md["face_w"])))
    assert face_w_abs <= D.WIDTH_AMT_MAX + 1e-9
    for t, m in maxima.items():
        assert per[t] <= m + 1e-9, (t, per[t], m)
        # occupancy stays at the dataset default ~0.35
        assert abs(n_trait[t] / n - W.DEFAULT_MORPH_P) < 0.03, (t, n_trait[t] / n)
        # empirical approaches the corrected (0.24) max, not the old 1.0-scale max
        assert per[t] > 0.85 * m, (t, per[t], m)
        old = (1.8 * (W.POP_TRAITS[t]["sd_deg"] if W.POP_TRAITS[t]["kind"] == "deg"
                      else W.POP_TRAITS[t]["cv"]))
        assert m < 0.30 * old + 1e-9  # ~0.24x the v8.2 raw max


def test_axis_sample_max_bounds_empirical():
    table = D.dataset_axis_max_table(SPEC, sigma_scale=0.30, force_sign=dict(D.UPDATE3_LOCKS))
    # helper matches the face_width / flat_jaw caps
    assert table["face_width"] == (-0.03618, 0.03618)
    assert table["flat_jawline"] == (0.0, 0.03618)
    n = 25000
    emp = {k: [0.0, 0.0] for k in SPEC}
    for i in range(n):
        P = draw(i, severity=1.15, seed=7)
        for k in SPEC:
            v = float(P.get(k) or 0.0)
            if v < emp[k][0]:
                emp[k][0] = v
            if v > emp[k][1]:
                emp[k][1] = v
    for k in SPEC:
        lo, hi = table[k]
        # face_width empirical can reach the *asym* cap 0.099, which the helper
        # reports as the symmetric cap; skip that known difference.
        if k == "face_width":
            assert emp[k][0] >= -D.WIDTH_ASYM_AMT_MAX - 1e-9
            assert emp[k][1] <= D.WIDTH_ASYM_AMT_MAX + 1e-9
            continue
        assert emp[k][0] >= lo - 1e-9, (k, emp[k], (lo, hi))
        assert emp[k][1] <= hi + 1e-9, (k, emp[k], (lo, hi))
        # force-max amt is exactly the helper endpoint
        used = D.axis_force_max_amt(k, SPEC, sigma_scale=0.30, force_sign=dict(D.UPDATE3_LOCKS))
        assert used in (lo, hi)


def test_width_stats_unchanged_from_v82():
    n = 6000
    widen = narrow = asym_n = 0
    n_on = 0
    tiers = {"mild": 0, "strong": 0, "extreme": 0}
    fw = []
    for i in range(n):
        P = draw(i)
        v = float(P["face_width"])
        fw.append(v)
        if v > 0:
            widen += 1
        elif v < 0:
            narrow += 1
        n_on += (v != 0)
        tier = P.get("width_asym_tier") or "none"
        if tier != "none":
            asym_n += 1
            tiers[tier] += 1
    # narrow_frac=0.12 => ~88% widen; allow sampling noise
    # (v8.4: stats are over width-ON samples; on-rate itself follows p=0.55)
    assert abs(n_on / n - SPEC["face_width"]["p"]) < 0.03, n_on / n
    # u14: female narrow_frac 0.12 -> 0.30 => ~70% widen
    nf = float(D.FEMALE_U14_OVERRIDES["face_width"]["narrow_frac"])
    assert abs(widen / n_on - (1.0 - nf)) <= 0.04, (widen / n_on, nf)
    assert abs(asym_n / n_on - 0.18) < 0.03, asym_n / n_on
    if asym_n:
        assert abs(tiers["mild"] / asym_n - 0.50) < 0.08
        assert abs(tiers["extreme"] / asym_n - 0.07) < 0.05
    assert max(abs(v) for v in fw) <= D.WIDTH_ASYM_AMT_MAX + 1e-9
    none_abs = []
    for i in range(n):
        P = draw(i)
        if (P.get("width_asym_tier") or "none") == "none":
            none_abs.append(abs(float(P["face_width"])))
    assert max(none_abs) <= D.WIDTH_AMT_MAX + 1e-9


def test_axis_on_rates_match_p():
    """v8.4: in sample_all every axis is an independent Bernoulli(p) (v8.3c: always on)."""
    n = 20000
    on = {k: 0 for k in SPEC}
    for i in range(n):
        P = draw(i, seed=11)
        for k in SPEC:
            on[k] += float(P.get(k) or 0.0) != 0.0
        assert set(P["active"]) >= {k for k in SPEC if float(P.get(k) or 0.0) != 0.0}
    for k, s in SPEC.items():
        p = float(s["p"])
        tol = 4.5 * (max(p * (1 - p), 1e-4) / n) ** 0.5 + 1e-3
        assert abs(on[k] / n - p) <= tol, (k, p, on[k] / n, tol)
    assert on["face_lf_warp"] == 0 and on["eye_size"] == 0      # p=0 axes stay off
    # p_scale scales the on-rate
    m = 6000
    half = sum(float(D.sample_params(np.random.default_rng([5, i]), SPEC, 1.0, 0.5, sample_all=True,
                                     sigma_scale=0.30, force_sign=dict(D.UPDATE3_LOCKS))["nose_deviate"]) != 0
               for i in range(m)) / m
    assert abs(half - 0.5 * SPEC["nose_deviate"]["p"]) < 0.02, half
    # number of active axes varies sample to sample (was a constant ~54 of 55)
    cnt = [sum(float(draw(i, seed=12).get(k) or 0) != 0 for k in SPEC) for i in range(2000)]
    assert max(cnt) - min(cnt) >= 8 and np.mean(cnt) < 0.6 * sum(1 for s in SPEC.values() if s["p"] > 0)


def test_v84_tuned_axes_and_gender_override():
    want = dict(nostril_width=(0.40, 0.080), nose_tip_width=(0.25, 0.090), nose_bridge_width=(0.25, 0.035),
                nose_deviate=(0.30, 0.075), nose_length=(0.45, 0.055), midface_length=(0.30, 0.030),
                philtrum_length=(0.35, 0.048), chin_length=(0.30, 0.0385), chin_tip_length=(0.30, 0.035),
                lower_face_scale=(0.30, 0.030), face_length=(0.35, 0.048), face_thirds=(0.35, 0.040))
    for g in ("female", "male", "all"):
        sp = D.spec_for_gender(g, D.spec_for_preset("natural", D.DEFAULT_SPEC))   # must not re-inflate
        for k, (p, sg) in want.items():
            if g == "male" and "p" in D.MALE_SPEC_OVERRIDES.get(k, {}):
                continue   # v8.4m: deliberate male p override (tests/test_v84m_male.py)
            if g == "female" and "p" in D.FEMALE_U15_OVERRIDES.get(k, {}):
                continue   # u15: deliberate female chin_length / chin_tip_length override (test_u15)
            # reference = this file's own DEFAULT_SPEC (Sky may retune p / sigma there)
            p, sg = D.DEFAULT_SPEC[k]["p"], D.DEFAULT_SPEC[k]["sigma"]
            assert abs(sp[k]["p"] - p) < 1e-9 and abs(sp[k]["sigma"] - sg) < 1e-9, (g, k, sp[k])
    for k in ("midface_length", "philtrum_length", "chin_length", "chin_tip_length",
              "lower_face_scale", "face_length", "face_thirds"):
        assert "tail" not in SPEC[k], k                       # heavy tail removed
    assert SPEC["nose_length"].get("tail") == "heavy"          # unchanged
    # width stays as v8.3c
    fw = SPEC["face_width"]
    assert fw["p"] == 0.55 and fw["sigma"] == 0.048 and \
        fw["narrow_frac"] == D.FEMALE_U14_OVERRIDES["face_width"]["narrow_frac"]   # female override
    # morph: nose_w / midface / chin_len halved, face_w untouched
    for t in ("nose_w", "midface", "chin_len"):
        assert W.POP_TRAITS[t]["mult"] == 0.5
    assert "mult" not in W.POP_TRAITS["face_w"]
    mx = D.morph_trait_maxima()
    assert abs(mx["nose_w"] - round(1.8 * 0.064 * 0.5 * 0.24, 5)) < 1e-9
    assert abs(mx["face_w"] - 0.01512) < 1e-9
    # nose_deviate: both sides, cap 0.06, ~p
    ds = [draw(i, seed=13) for i in range(8000)]
    on = [P for P in ds if float(P["nose_deviate"]) != 0]
    assert max(abs(float(P["nose_deviate"])) for P in on) <= D.NOSE_DEVIATE_AMT_MAX + 1e-9
    left = sum(P["nose_deviate_side"] == "left" for P in on) / len(on)
    assert 0.45 < left < 0.55, left


def test_width_off_samples_are_clean():
    """No width => no width_follow / asym / aspect-coupling damping of the vertical axes."""
    seen = 0
    for i in range(3000):
        P = draw(i, seed=14)
        if float(P["face_width"]) == 0:
            seen += 1
            assert P["face_aspect_mode"] == "none" and P["width_follow"] == 0.0
            assert (P.get("width_asym_tier") or "none") == "none"
    assert seen > 1000


def test_forced_axes_ignore_p():
    """preview isolate / non-isolate force paths turn the axis on regardless of p."""
    import preview_u12 as pv
    spec = D.spec_for_gender("female", D.spec_for_preset("natural", D.DEFAULT_SPEC))
    axes = ["nose_deviate", "midface_length", "nostril_width", "chin_length"]
    for isolate in (True, False):
        for i in range(60):
            rng = np.random.default_rng(i)
            P = pv.force_params(spec, axes, isolate, rng, "female", 0.30, "natural", 1.0, 1.0)
            for k in axes:
                assert k in P["active"] and float(P[k]) != 0.0, (isolate, i, k)
    P = pv.force_params(spec, axes, True, np.random.default_rng(0), "female", 0.30, "natural", 1.0, 1.0,
                        force_max=True)
    assert abs(P["nose_deviate"]) == D.NOSE_DEVIATE_AMT_MAX


# ---------------- v8.4y: far-side foreshortening in --pose3d (landmark mesh only, no model needed) --------
def _mesh():
    return np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)


def _yawed(yaw_deg, size=512):
    """frontal mesh rotated about the vertical axis through its centroid -> (pts3, frame, dn, d_canon_sym, Lc, G)"""
    from fdlib import pose3d as P3
    P0 = _mesh()
    c = P0.mean(0)
    t = np.radians(yaw_deg); cy, sy = np.cos(t), np.sin(t)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Q = ((P0 - c) @ Ry.T + c).astype(np.float32)
    fr = P3.symmetry_frame(Q)
    G = size // 2
    Lc, _ = P3.canonical_landmarks(Q, fr)
    dn = P3.depth_and_normals(Q, fr, size, G, Lc)
    return Q, fr, dn, Lc, G


def _sym_width_field(Lc, G, size=512, keys=("face_width", "cheek_width", "jaw_width")):
    """canonical (frontal) width field from the real generator: face / cheek / jaw width at their caps."""
    g = D.face_geometry(Lc)
    amts = {"face_width": 0.036, "cheek_width": 0.028, "jaw_width": 0.038, "forehead_width": 0.038}
    out = 0
    for k in keys:
        P = dict(active=[k]); P[k] = amts[k]
        d, _, _ = D.build_and_clip_grouped(g, P, Lc, size, G, 0.5, 0.0)
        out = out + d
    return np.asarray(out, np.float32)


def _rel_far_near(Q, d, size=512):
    """relative outward width change of the far half over the near half.
    For the cheek-to-jaw rows, take the outer half (0.5-1.0 of the half-width) of each half-face in the image:
    rel = mean outward x-displacement / half-width.  Returns (far_rel / near_rel, far_hw, near_hw).
    The far half-width is the signed landmark half-width floored at 0.08 * near (hidden contour at 45 deg)."""
    from fdlib import pose3d as P3
    mid = Q[P3._MIDLINE]
    a, b = np.polyfit(mid[:, 1], mid[:, 0], 1)
    G = d.shape[0]; h = size / G
    gx = (np.arange(G) + 0.5) * h - 0.5
    X, _ = np.meshgrid(gx, gx)
    prs = ((93, 323), (172, 397), (234, 454))
    hl = np.mean([(a * Q[i, 1] + b) - Q[i, 0] for i, j in prs]); hr = np.mean([Q[j, 0] - (a * Q[j, 1] + b) for i, j in prs])
    fs = -1.0 if hl < hr else 1.0
    hf, hn = (hl, hr) if fs < 0 else (hr, hl)
    hf = max(hf, 0.08 * hn)
    rows = (gx >= Q[93, 1]) & (gx <= Q[172, 1])
    s = fs * (X - (a * gx + b)[:, None])                  # > 0 on the far side
    far = (s > 0.5 * hf) & (s < hf) & rows[:, None]
    near = (-s > 0.5 * hn) & (-s < hn) & rows[:, None]
    out_far = float((fs * d[..., 0])[far].mean()); out_near = float((-fs * d[..., 0])[near].mean())
    return (out_far / hf) / (out_near / hn), hf, hn


def test_far_side_yaw0_identity():
    """at yaw 0 (and tiny yaw) foreshorten == v84 bit for bit, so frontal-ish data is untouched."""
    from fdlib import pose3d as P3
    for yaw in (0.0, 0.4, -0.7):
        Q, fr, dn, Lc, G = _yawed(yaw)
        d = _sym_width_field(Lc, G)
        a = P3.pullback_field(d, fr, dn, 512, far_mode="v84", pts3=Q)
        b = P3.pullback_field(d, fr, dn, 512, far_mode="foreshorten", pts3=Q)
        assert np.array_equal(a, b), yaw
        a = P3.pullback_field(d, fr, dn, 512, damp=False, far_mode="v84", pts3=Q)
        b = P3.pullback_field(d, fr, dn, 512, damp=False, far_mode="foreshorten", pts3=Q)
        assert np.array_equal(a, b), yaw
    # exact identity frame (R = I): field equals the canonical field
    Q, fr, dn, Lc, G = _yawed(0.0)
    fr = dict(fr, R=np.eye(3), yaw_deg=0.0)
    d = _sym_width_field(Lc, G)
    assert np.array_equal(P3.pullback_field(d, fr, dn, 512, far_mode="v84", pts3=Q),
                          P3.pullback_field(d, fr, dn, 512, far_mode="foreshorten", pts3=Q))


def test_far_side_relative_change_not_larger():
    """v84: far half gets a much larger RELATIVE change; v8.4y: far/near relative ratio <= 1 at 30 and 45 deg."""
    from fdlib import pose3d as P3
    for yaw in (30.0, -30.0, 45.0, -45.0):
        Q, fr, dn, Lc, G = _yawed(yaw)
        d = _sym_width_field(Lc, G)
        r84, _, _ = _rel_far_near(Q, P3.pullback_field(d, fr, dn, 512, far_mode="v84", pts3=Q))
        rfs, hf, hn = _rel_far_near(Q, P3.pullback_field(d, fr, dn, 512, far_mode="foreshorten", pts3=Q))
        assert hf < 0.5 * hn                       # the far half really is foreshortened in the image
        assert 0.0 <= rfs <= 1.0, (yaw, rfs, r84)
        assert rfs < r84, (yaw, rfs, r84)
        if abs(yaw) == 30.0:
            assert r84 > 1.4, (yaw, r84)           # the v8.4 problem (far half changes MORE, relatively) is there
    # and a mid yaw: far side is reduced but never exceeds the near side
    Q, fr, dn, Lc, G = _yawed(15.0)
    d = _sym_width_field(Lc, G)
    rfs, _, _ = _rel_far_near(Q, P3.pullback_field(d, fr, dn, 512, far_mode="foreshorten", pts3=Q))
    assert rfs <= 1.0, rfs


def test_far_side_near_side_and_vertical_unchanged():
    """near half (away from the midline) is exactly the v84 field; vertical component only has the v84 visibility."""
    from fdlib import pose3d as P3
    for yaw in (30.0, -30.0, 45.0):
        Q, fr, dn, Lc, G = _yawed(yaw)
        d = _sym_width_field(Lc, G)
        a = P3.pullback_field(d, fr, dn, 512, far_mode="v84", pts3=Q)
        b = P3.pullback_field(d, fr, dn, 512, far_mode="foreshorten", pts3=Q)
        fac, info = P3.far_side_factor(Q, fr, 512, G)
        assert info["applied"] and fac.shape == (G, G) and fac.min() >= P3.FAR_R_MIN ** P3.FAR_GAMMA - 1e-6 and fac.max() <= 1.0 + 1e-6
        assert np.array_equal(a[..., 1], b[..., 1])                       # vertical untouched
        near = fac > 0.99999
        assert near.mean() > 0.4 and np.abs(a[near] - b[near]).max() < 1e-3   # near half: same as v84 (<0.001 px)
        assert (np.abs(b[..., 0]) <= np.abs(a[..., 0]) + 1e-6).all()      # never larger than v84
        # smooth: no seam at the midline (factor changes slowly between neighbouring cells)
        assert np.abs(np.diff(fac, axis=1)).max() < 0.2 and np.abs(np.diff(fac, axis=0)).max() < 0.2


def test_far_side_asym_tiers_jacobian_and_modes():
    """per-side asymmetric width tiers / everything else still work through the yaw pull-back; Jacobian guard passes."""
    from fdlib import pose3d as P3
    Q, fr, dn, Lc, G = _yawed(35.0)
    g = D.face_geometry(Lc)
    n_asym, n = 0, 0
    for i in range(120):
        rng = np.random.default_rng([7, i])
        sev = SEV(rng)
        P = D.sample_params(rng, SPEC, sev, 1.0, sample_all=True, sigma_scale=0.30, peak_active=4,
                            force_sign=dict(D.UPDATE3_LOCKS), width_asym_prob=0.9)
        d_c, _, _ = D.build_and_clip_grouped(g, P, Lc, 512, G, 0.5, 2.75)
        asym = (P.get("width_asym_tier") or "none") != "none"
        for mode in ("v84", "foreshorten"):
            for damp in (True, False):
                di = P3.pullback_field(d_c, fr, dn, 512, damp=damp, far_mode=mode, pts3=Q)
                assert np.isfinite(di).all()
                _, _, jm = D.scale_field_to_jac(di, 512, min_jac=0.5)
                assert jm > 0.5, (i, mode, damp, jm)
        if asym:
            n_asym += 1
            a = P3.pullback_field(d_c, fr, dn, 512, far_mode="v84", pts3=Q)
            b = P3.pullback_field(d_c, fr, dn, 512, far_mode="foreshorten", pts3=Q)
            fac, _ = P3.far_side_factor(Q, fr, 512, G)
            nr = fac > 0.99999
            assert np.abs(a[nr] - b[nr]).max() < 1e-3 and np.abs(b).max() > 0
        n += 1
    assert n_asym > 20
    # --no-far-damp ablation still works in both modes; far_mode='v84' is the old function
    d = _sym_width_field(Lc, G)
    a = P3.pullback_field(d, fr, dn, 512, damp=False, far_mode="v84", pts3=Q)
    b = P3.pullback_field(d, fr, dn, 512, damp=False, far_mode="foreshorten", pts3=Q)
    assert np.abs(b[..., 0]).sum() < np.abs(a[..., 0]).sum() and np.array_equal(a[..., 1], b[..., 1])


def test_dataset_version_and_cli():
    assert D.DATASET_VERSION == "v8.4m3u15"
    import generate_dataset as gd
    ap = gd.build_parser()
    assert ap.parse_args(["--input", "x", "--output", "y"]).far_side_mode == "foreshorten"
    assert ap.parse_args(["--input", "x", "--output", "y", "--far-side-mode", "v84", "--no-far-damp"]).far_side_mode == "v84"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
