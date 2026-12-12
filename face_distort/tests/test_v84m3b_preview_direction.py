"""v8.4m3b: preview_u12 --all-axes / --direction (Sky t239u). python tests/test_v84m3b_preview_direction.py

Checks the sign of every axis under --direction default / reverse for male and female, the
sampler interaction rules, that the old --force-axis/--width-sign path is unchanged, and that
the stacked fields build (fold guard keeps min Jacobian >= 0.5)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from fdlib import distortions as D
import preview_u12 as PV

L = np.load(os.path.join(HERE, "data", "frontal_mesh_512.npy")).astype(np.float64)[:, :2]
G = D.face_geometry(L)
SIZE = 512
NO_REVERSE = ("flat_jawline", "nose_deviate", "jaw_rounding")


def _spec(g):
    return PV.build_preview_spec(g)


def test_all_axes_list():
    for g in ("male", "female"):
        sp = _spec(g)
        axes = PV.all_axes_list(sp, 1.0)
        assert axes[-1] == "region_morph"
        assert set(axes[:-1]) == {k for k, s in sp.items() if float(s.get("p", 0) or 0) > 0}
        for k in ("eye_size", "cheekbone_prominence", "face_lf_warp"):
            assert k not in axes, (g, k)
        assert ("jaw_rounding" in axes) == (g == "male")
        assert "region_morph" not in PV.all_axes_list(sp, 0.0)
        assert "flat_jawline" not in PV.all_axes_list(sp, 1.0, exclude=["flat_jawline"])


def test_signs_every_axis_both_directions():
    for g in ("male", "female"):
        sp = _spec(g)
        for k in PV.all_axes_list(sp, 1.0):
            if k == "region_morph":
                continue
            lo, hi = D.axis_sample_max(k, sp, force_sign=dict(D.UPDATE3_LOCKS))
            mode = PV.axis_effective_mode(sp, k)
            dv = PV.direction_amt(sp, k, "default")
            rv = PV.direction_amt(sp, k, "reverse")
            if mode == "neg":
                assert dv < 0 and dv == lo and rv == hi and rv >= 0, (g, k, dv, rv)
            else:
                assert dv > 0 and dv == hi and rv == lo and rv <= 0, (g, k, mode, dv, rv)
            if mode in ("bias_pos", "bimodal", "signed"):
                assert rv < 0 and abs(rv + dv) < 1e-9, (g, k, dv, rv)   # same max both sides
            if k in NO_REVERSE:
                assert rv == 0.0, (g, k)


def test_eye_lock_exempt_quirk_fixed():
    m, f = _spec("male"), _spec("female")
    for k in ("eye_width", "eye_opening"):
        s = m[k]
        dv, rv = PV.direction_amt(m, k, "default"), PV.direction_amt(m, k, "reverse")
        assert dv < 0 < rv, (k, dv, rv)                                 # default SHRINKS
        assert abs(rv - abs(dv) * float(s["reverse_scale"])) < 2e-5, (k, dv, rv)
        # old API unchanged: sign '+' still returns the enlargement for lock_exempt eyes
        assert D.axis_force_max_amt(k, m, sign="+", force_sign=dict(D.UPDATE3_LOCKS)) == rv
        # female: locked by UPDATE3_LOCKS -> no enlargement in the dataset -> reverse 0
        assert PV.direction_amt(f, k, "default") < 0 and PV.direction_amt(f, k, "reverse") == 0.0
    for g in ("male", "female"):
        sp = _spec(g)
        if g == "male":
            assert PV.direction_amt(sp, "nostril_width", "reverse") == 0.0    # wider-only lock
        else:   # u14 female: lock_exempt, reverse side = -0.7 x widen max
            dv, rv = PV.direction_amt(sp, "nostril_width", "default"), PV.direction_amt(sp, "nostril_width", "reverse")
            assert rv < 0 < dv and abs(rv + 0.7 * dv) < 2e-5, (dv, rv)
        assert PV.direction_amt(sp, "eye_asym_scale", "reverse") == 0.0
        fw_lo, fw_hi = D.face_width_sample_limits(sp)
        assert PV.direction_amt(sp, "face_width", "default") == fw_hi
        assert PV.direction_amt(sp, "face_width", "reverse") == fw_lo


def test_direction_params_interactions():
    rng = np.random.default_rng(0)
    m = _spec("male")
    axes = PV.all_axes_list(m, 1.0)
    P = PV.direction_params(m, axes, "default", rng, "male")
    assert P["jaw_rounding"] == 0.0 and P["jaw_rounding_dropped"] == "flat_jawline"
    assert "jaw_rounding" not in P["active"]
    assert P["flat_jawline"] == D.FLAT_JAW_AMT_MAX
    hi = PV.direction_amt(m, "jaw_width", "default")
    assert abs(P["jaw_width"] - round(hi * 0.45, 5)) < 1e-9 and P["flat_jawline_damp"]["jaw_width"] == 0.45
    assert P["forehead_profile"] == "shift" and P["face_aspect_mode"] == "both"
    assert P["eye_width"] < 0 and P["eye_opening"] < 0
    assert P["morph_deltas"]["eye_w"] < 0 and P["morph_deltas"]["face_w"] > 0
    # without flat_jawline: jaw_rounding stays, a squarer gonial flips soft (sampler rule)
    P2 = PV.direction_params(m, PV.all_axes_list(m, 1.0, exclude=["flat_jawline"]), "default", rng, "male")
    assert P2["jaw_rounding"] == 1.0 and P2["gonial_angle"] < 0 and P2["gonial_flipped_by_rounding"]
    # reverse: no flat / rounding, eyes enlarge, morph flipped
    R = PV.direction_params(m, axes, "reverse", rng, "male")
    assert R["flat_jawline"] == 0 and R["jaw_rounding"] == 0 and "flat_jawline_damp" not in R
    assert R["eye_width"] > 0 and R["eye_opening"] > 0 and R["face_width"] < 0
    assert R["morph_deltas"]["eye_w"] > 0
    assert R["face_aspect_mode"] == "both"            # male face_length is two-sided
    # female reverse: face_length (one-sided) < 0 only exists in wide_short -> verticals x0.25
    f = _spec("female")
    FR = PV.direction_params(f, PV.all_axes_list(f, 1.0), "reverse", rng, "female")
    assert FR["face_aspect_mode"] == "wide_short" and FR["face_length"] < 0
    assert "jaw_rounding" not in FR and FR.get("forehead_profile") == "shift"   # Sky 2026-12-08: female shift profile
    # left/right sides are random per image
    sides = {PV.direction_params(m, axes, "default", np.random.default_rng(i), "male")["eye_asym_side"]
             for i in range(20)}
    assert sides == {"left", "right"}


def test_old_force_path_unchanged():
    m = _spec("male")
    rng = np.random.default_rng(3)
    P = PV.force_params(m, ["eye_width", "face_width", "gonial_angle"], True, rng, "male",
                        0.30, "natural", 1.0, 1.0, width_sign="+", force_max=True)
    assert P["eye_width"] > 0                     # legacy: '+' shows the enlargement side
    assert P["face_width"] == D.face_width_sample_limits(m)[1]
    P = PV.force_params(m, ["eye_width", "face_width"], True, rng, "male",
                        0.30, "natural", 1.0, 1.0, width_sign="-", force_max=True)
    assert P["face_width"] == D.face_width_sample_limits(m)[0]


def test_stacked_fields_build_and_guard():
    for g in ("male", "female"):
        sp = _spec(g)
        for direction in ("default", "reverse"):
            P = PV.direction_params(sp, PV.all_axes_list(sp, 1.0), direction,
                                    np.random.default_rng(1), g)
            d, rs, _ = D.build_and_clip_grouped(G, P, L, SIZE, SIZE // 2, 0.5, 0.0)
            assert np.isfinite(d).all()
            dfield, s, jm = D.scale_field_to_jac(d, SIZE, min_jac=0.5)
            assert 0 < s <= 1.0 and jm >= 0.5 - 1e-6, (g, direction, s, jm)
            print(f"  {g:6s} {direction:7s} fold-guard scale={s:.3f} max|d|={np.linalg.norm(dfield, axis=-1).max():.1f}px")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
