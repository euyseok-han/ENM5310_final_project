"""Realistic facial distortions via ONE dense displacement field.

Convention (important for the model side):
  d(p)  "restoration flow" in OUTPUT pixels, defined on the y (ground truth) grid:
        the feature located at p in y appears at p + d(p) in x.   =>   y(p) = x(p + d(p)).
        So d is directly the flow a flow-predicting U-Net should output to turn x back into y.
  u(q)  pull map used for cv2.remap:  x(q) = y(q + u(q)),  u = inverse of d (fixed-point iteration).
All displacement amounts are given as fractions of the face width fw (= ear-to-ear distance of the
mesh) or relative scales, so they are resolution independent.

Directions are fixed to the typically less-attractive side whenever that is clear (wider midface
features, longer nose/philtrum, drooping canthal tilt, narrower mouth, thinner lips, smaller eyes).
Signed modes are kept only when both directions are clearly unattractive deviations.
`--severity low` is roughly the older milder default; the new medium is ~1.6–2× stronger.
"""
import cv2
import numpy as np
from pathlib import Path

from .landmarks import GROUPS, IDX, forehead_points

DATASET_VERSION = "v8.4m3u14"

# ---- v8.1 width controls (ONLY face_width / width_asym; all other axes are unchanged from v7) ----
# User-approved visual reference: preview_u12 --isolate --force-strength 1.9
#   (amt = sigma * 0.30 * 1.15 * 1.9 = 0.03146, plus isolate width_follow=0.60).
# The v8 zip's sampler max (0.2055 amt after tail / +55% ramp / +50% boost, Jacobian relaxed)
# was ~6x stronger than that preview. v8.1 caps the *sampler* so the realized maximum is
# ~0.90x the 1.9 preview, never above it. WIDTH_MAX_BOOST is disabled. The v7 high-z +55%
# ramp and heavy tail still run, then the cap clips the rare upper tail.
#
# The earlier v8 Jacobian relaxation (protected_zone / BG_MIN_JAC) and WIDTH_CLIP_MULT and
# invert_flow iteration bump are REVERTED so non-width warps (and mixed samples' non-width
# components under the v7 jac clamp) match v7 exactly.

PREVIEW_19_AMT = round(0.048 * 0.30 * 1.15 * 1.9, 5)  # 0.03146; isolate --force-strength 1.9
WIDTH_AMT_MAX = round(1.15 * PREVIEW_19_AMT, 5)     # v8.2: 0.03618 (+28% vs v8.1); dataset widen/narrow cap
PREVIEW_19_ASYM_AMT = 0.11                           # isolate --force-width-asym floors to this
WIDTH_ASYM_AMT_MAX = round(0.90 * PREVIEW_19_ASYM_AMT, 5)  # 0.099; slightly below the 1.9 strong preview

WIDTH_MAX_BOOST = 0.0        # disabled in v8.1 (v8 was 0.50; caused the overshoot with the jac change)
WIDTH_BOOST_LO_Z = 1.20      # unused while BOOST=0; kept so face_width_sample_limits stays defined
WIDTH_AMT_REF = 0.137        # v7 jac-limited amt, kept for documentation only

WIDTH_ASYM_TIERS = ("mild", "strong", "extreme")
DEFAULT_WIDTH_ASYM_TIER_PROBS = (0.50, 0.43, 0.07)   # extreme (opposite direction) is rare
WIDTH_ASYM_WEAK_MUL = {
    "mild": (0.30, 0.60),        # weak side moves 30-60% as much -> clearly different, not extreme
    "strong": (0.0, 0.0),        # weak side does not move at all
    "extreme": (-0.70, -0.30),   # weak side moves the OPPOSITE way (rare)
}
# Floor so an asym sample is visible, but never above WIDTH_ASYM_AMT_MAX.
WIDTH_ASYM_MIN_AMT = (0.055, 0.099)
WIDTH_ASYM_PREVIEW_FLOOR = 0.11  # preview --force-width-asym without --force-max (legacy 1.9 command)

# v8.3: width/asym unchanged from v8.2 (WIDTH_AMT_MAX=0.03618, narrow_frac=0.12,
# tiers 0.50/0.43/0.07, asym cap 0.099). New: cap flat_jawline at the same
# absolute max as symmetric face_width; morph uses DEFAULT_MORPH_SCALE * morph_scale
# so --morph-scale 1.0 is the designed 0.24 (v8.2 passed 1.0 raw, ~4.2x too strong);
# morph face_w is clipped to ±WIDTH_AMT_MAX; --force-max is defined for every axis.
FLAT_JAW_AMT_MAX = WIDTH_AMT_MAX  # 0.03618; Sky t186u
NOSE_DEVIATE_AMT_MAX = 0.06      # v8.3c: Sky t191u (0.09 still too bent on some faces)
JAW_ROUND_AMT_MAX = 1.0          # v8.4m3: jaw_rounding is a blend fraction toward a round arc (1 = on the arc)

# name: probability p, gaussian sigma, mode ('signed' | 'pos' | 'neg'); values clipped at ±2σ.
# Distances are fractions of face width fw; scale changes are relative (0.10 = 10%).
#  +y is down, +x is to the viewer's right (subject's left).
DEFAULT_SPEC = {
    # All default modes are one-sided toward the less-attractive direction.
    # Gender overrides (jaw / chin / brow) are applied in spec_for_gender().
    # --- eyes (independent axes) ---
    "eye_width":       dict(p=0.5, sigma=0.4, mode="neg",
                            reverse_frac=0.40, reverse_scale=1.0),  # 가로 축소, 20%는 확대 (update7: 뚜렷하게)
    "eye_opening":     dict(p=0.5, sigma=0.4, mode="neg", reverse_frac=0.40, reverse_scale=1.0),     # 세로/눈꺼풀 틈 축소 (가우시안, update7 강화)
    "eye_size":        dict(p=0.0,  sigma=0.090, mode="neg"),     # legacy; natural에서는 끔 (width+opening으로 분리)
    "eye_tilt":        dict(p=0.4, sigma=0.050, mode="pos"),     # 눈꼬리 처짐
    "eye_tilt_asym":   dict(p=0.2, sigma=0.034, mode="pos"),     # 한쪽만 추가 처짐 (v8.4: p로 켜짐)
    "eye_distance":    dict(p=0.32, sigma=0.028, mode="pos"),     # 미간 벌어짐 (update3)
    "eye_vertical":    dict(p=0.35, sigma=0.08, mode="signed"),     # 눈 위치 하강
    "eye_asym_shift":  dict(p=0.2, sigma=0.036, mode="signed"),  # 한쪽 눈 위/아래 (update9 약간 강화)
    "eye_asym_scale":  dict(p=0.2, sigma=0.16, mode="neg"),     # 한쪽 눈만 더 작아짐
    "eye_asym_opening": dict(p=0.2, sigma=0.18, mode="neg"),    # 한쪽 눈꺼풀 틈만 더 좁아짐
    "brow_eye_gap":    dict(p=0.32, sigma=0.020, mode="neg"),     # default: 눈썹 하강; male override: 상승
    "brow_tilt":       dict(p=0.35, sigma=0.018, mode="pos"),     # 눈썹 꼬리 처짐
    "brow_arch":       dict(p=0.22, sigma=0.014, mode="pos"),     # 아치 납작 (중간이 내려감)
    # --- nose / midface / mouth ---
    "nostril_width":   dict(p=0.40, sigma=0.10, mode="pos"),     # 콧볼 확대 (v8.4: p0.70→0.40, σ0.120→0.080)
    "nose_length":     dict(p=0.4, sigma=0.035, mode="pos", tail="heavy"),  # 코 길어짐 (v8.4: p0.60→0.45)
    "nose_tip_width":  dict(p=0.25, sigma=0.090, mode="pos"),     # 코끝 넓어짐 (v8.4: p0.30→0.25, σ0.140→0.090)
    "nose_bridge_width": dict(p=0.25, sigma=0.035, mode="pos"),   # 콧대 넓어짐 (v8.4: p0.32→0.25, σ0.050→0.035)
    "nose_vertical":   dict(p=0.30, sigma=0.033, mode="pos"),     # 코 전체 하강
    "nose_deviate":    dict(p=0.30, sigma=0.05, mode="pos", tail="heavy"),  # 콧대 휨/C커브 (v8.4: p0.65→0.30; σ/cap 0.06 유지)
    "nose_axis_tilt":  dict(p=0.55, sigma=0.045, mode="pos"),     # 콧대 축 기울기
    "nose_ala_asym":   dict(p=0.2, sigma=0.040, mode="pos"),     # 한쪽 콧볼 더 크거나 높음
    "midface_length":  dict(p=0.30, sigma=0.023, mode="pos"),     # 중안부 길어짐 (v8.4: p0.55→0.30, σ0.048→0.030, heavy 제거)
    "philtrum_length": dict(p=0.35, sigma=0.048, mode="pos"),     # 인중 길어짐 (v8.4: p0.60→0.35, heavy 제거)
    "mouth_width":     dict(p=0.28, sigma=0.100, mode="neg"),     # 입 좁아짐
    "lips_thin":       dict(p=0.22, sigma=0.160, mode="pos"),     # 입술 전체 얇아짐
    "upper_lip_thin":  dict(p=0.28, sigma=0.150, mode="pos"),     # 윗입술만
    "lower_lip_thin":  dict(p=0.26, sigma=0.150, mode="pos"),     # 아랫입술만
    "mouth_corner_droop": dict(p=0.40, sigma=0.040, mode="pos"),  # 입꼬리 처짐 (fw)
    "mouth_corner_asym":  dict(p=0.2, sigma=0.04, mode="signed"),  # 한쪽 입꼬리 위/아래 (update9)
    "mouth_tilt":      dict(p=0.55, sigma=0.05, mode="signed"),  # 입술선 전체 기울기
    "mouth_shift":     dict(p=0.50, sigma=0.05, mode="signed"),  # 입 전체 횡이동
    "upper_lip_asym":  dict(p=0.50, sigma=0.05, mode="pos"),     # 윗입술 한쪽만
    "mouth_vertical":  dict(p=0.45, sigma=0.018, mode="pos"),     # 입 위치 하강
    # --- jaw / chin / cheeks / forehead ---
    "jaw_width":       dict(p=0.50, sigma=0.038, mode="bimodal"), # 너무 넓거나 너무 좁음 (둘 다 못생김)
    "chin_length":     dict(p=0.40, sigma=0.1, mode="pos"),    # 턱이 커/길어짐 (v8.4: p0.45→0.30, σ0.055→0.0385 (×0.7), heavy 제거)
    "chin_tip_length": dict(p=0.40, sigma=0.1, mode="pos"),     # 턱끝만 길어짐 (v8.4: p0.50→0.30, σ0.050→0.035 (×0.7), heavy 제거)
    "chin_protrusion": dict(p=0.50, sigma=0.1, mode="pos", tail="heavy"),  # 주걱턱 (2D: 턱끝 길고 볼록, 턱입술고랑 하강)
    "chin_width":      dict(p=0.40, sigma=0.030, mode="pos"),     # 턱 가로가 커짐
    "gonial_angle":    dict(p=0.35, sigma=0.05, mode="pos"),     # 각진 턱 (gonion 아래·바깥)
    # update12: flatten a V-jaw into a straighter / boxier jawline (weak chin + wide side jaw).
    # independent_p: even under sample_all, only this fraction of samples get it
    # (avoids teaching "every wide jaw should be V-lined").
    "flat_jawline":    dict(p=0.33, sigma=0.1, mode="pos", independent_p=True),
    "cheek_width":     dict(p=0.40, sigma=0.028, mode="bias_pos", narrow_frac=0.12),  # update12b: widen or narrow
    "cheek_drop":      dict(p=0.28, sigma=0.024, mode="pos"),     # 광대 하강
    "cheekbone_pointed": dict(p=0.35, sigma=0.04, mode="pos"),   # 뾰족/각진 광대
    "cheekbone_protrusion": dict(p=0.35, sigma=0.04, mode="pos"),# 돌출 광대 (더 넓은 측면 볼륨)
    "cheekbone_prominence": dict(p=0.0, sigma=0.04, mode="pos"), # legacy alias → protrusion
    "cheek_puff":      dict(p=0.50, sigma=0.034, mode="pos"),     # 볼살
    "lower_face_scale": dict(p=0.30, sigma=0.050, mode="pos"),    # 하안부 비율 커짐 (v8.4: p0.55→0.30, σ0.048→0.030, heavy 제거)
    "double_chin":     dict(p=0.40, sigma=0.05, mode="pos", tail="heavy"),  # 대부분 보통, 일부는 심한 이중턱
    "face_asymmetry":  dict(p=0.20, sigma=0.018, mode="pos"),     # 한쪽 얼굴 살짝
    "brow_height_asym": dict(p=0.55, sigma=0.022, mode="signed"), # 한쪽 눈썹 높이
    "chin_shift":      dict(p=0.55, sigma=0.018, mode="signed"), # 턱/턱선 가벼운 횡이동
    "forehead_height": dict(p=0.50, sigma=0.065, mode="pos", tail="heavy", profile="shift"),  # update12: taller forehead more often/stronger so the model shrinks a large forehead
    "forehead_width":  dict(p=0.70, sigma=0.038, mode="pos", tail="heavy"),  # update12b: lower σ; smooth broad width, no corner horns
    "face_width":      dict(p=0.55, sigma=0.048, mode="bias_pos", narrow_frac=0.12,
                            tail="heavy", tail_p=0.30, tail_lo=2.55, tail_hi=3.50,
                            wh_couple=True),                      # update12b: 65/35 widen/narrow; heavier tail (~+50% cap)
    "face_length":     dict(p=0.35, sigma=0.048, mode="pos"),     # 얼굴 세로 (v8.4: p0.55→0.35, heavy 제거)
    "face_thirds":     dict(p=0.35, sigma=0.040, mode="pos"),     # 이마:중안:하안 비율 불균형 (v8.4: p0.55→0.35, heavy 제거)
    "face_lf_warp":    dict(p=0.20, sigma=0.010, mode="pos"),
    "ordinary_dev":    dict(p=0.55, sigma=0.40, mode="pos"),
}

# Previous milder 11-type spec (pre-strength-bump). Use with --spec mild.
MILD_SPEC = {
    "eye_asym_shift":  dict(p=0.30, sigma=0.012, mode="signed"),
    "eye_asym_scale":  dict(p=0.20, sigma=0.050, mode="signed"),
    "eye_distance":    dict(p=0.35, sigma=0.020, mode="signed"),
    "eye_size":        dict(p=0.30, sigma=0.060, mode="neg"),
    "jaw_width":       dict(p=0.30, sigma=0.025, mode="pos"),
    "chin_length":     dict(p=0.20, sigma=0.020, mode="signed"),
    "forehead_height": dict(p=0.30, sigma=0.035, mode="pos"),
    "forehead_width":  dict(p=0.20, sigma=0.020, mode="pos"),
    "nostril_width":   dict(p=0.30, sigma=0.070, mode="pos"),
    "nose_length":     dict(p=0.15, sigma=0.015, mode="signed"),
    "mouth_width":     dict(p=0.25, sigma=0.070, mode="signed"),
}

# low ≈ previous default (new sigmas are ~1.6–2×; 0.55× recovers the old look)
# dramatic is a mixed-style range skewed high (×U[1.0, 1.9]), used with more
# active types per sample (typically 4–8, mean ~6).
SEVERITY = {"low": 0.55, "mild": 0.55, "medium": 1.0, "high": 1.35}
SEVERITY_RANGES = {
    "mixed": (0.65, 1.40),
    "dramatic": (1.00, 1.90),
    "natural": (0.85, 1.15),       # each type on with its own p (v8.4); per-type strength is random (most weak)
    "ugly": (0.90, 1.35),          # same all-on scheme, slightly stronger; still realism-clipped
}


def parse_severity(s):
    """'low'|'mild'|'medium'|'high'|'mixed'|'dramatic'|'natural'|'ugly'|float -> callable(rng)->multiplier."""
    if isinstance(s, str) and s in SEVERITY_RANGES:
        lo, hi = SEVERITY_RANGES[s]
        return lambda rng, lo=lo, hi=hi: float(rng.uniform(lo, hi))
    v = SEVERITY[s] if isinstance(s, str) and s in SEVERITY else float(s)
    return lambda rng, v=v: v


def default_active_range(severity_name):
    """Recommended (min_active, max_active, peak) for a named severity.

    `natural` / tamed `ugly` apply *all* types (sample_all=True); these counts
    are unused unless the user overrides with --min-active/--max-active and
    disables all-on.
    """
    if isinstance(severity_name, str) and severity_name in ("natural", "ugly"):
        # unused when sample_all=True (the default for these presets)
        return 2, 6, 4
    if isinstance(severity_name, str) and severity_name == "dramatic":
        return 4, 8, 6
    return 2, 6, 4


# Hand-designed update3 locks: 콧볼 wider-only, eyes smaller-only.
UPDATE3_LOCKS = {
    "nostril_width": "pos",
    "eye_width": "neg",
    "eye_opening": "neg",
    "eye_size": "neg",
    "eye_asym_scale": "neg",
}

# Per-type tweaks for the all-on `natural` (and tamed ugly) presets.
NATURAL_SPEC_TWEAKS = {
    "face_lf_warp": dict(p=0.0, sigma=0.004),          # off (저주파 랜덤은 기괴함의 원인)
    "ordinary_dev": dict(sigma=0.22, mode="pos"),
    "eye_size": dict(p=0.0),                           # width/opening으로 분리
    "cheekbone_prominence": dict(p=0.0),               # pointed + protrusion으로 분리
    # update7: do NOT shrink eye/asym/nose_deviate here — those axes were
    # nearly invisible at sigma_scale=0.30 because of these reductions.
}


def spec_for_preset(severity_name, spec):
    """Copy of spec with natural/ugly all-on tweaks applied."""
    out = {k: dict(v) for k, v in spec.items()}
    if isinstance(severity_name, str) and severity_name in ("natural", "ugly"):
        for k, tw in NATURAL_SPEC_TWEAKS.items():
            if k in out:
                out[k].update(tw)
    return out


def uses_sample_all(severity_name):
    return isinstance(severity_name, str) and severity_name in ("natural", "ugly")


# Frozen update8 axis settings, for A/B measurement only. Generation uses DEFAULT_SPEC.
UPDATE9_ONLY_AXES = (
    "chin_tip_length", "chin_protrusion", "face_thirds",
    "nose_axis_tilt", "mouth_tilt", "mouth_shift", "upper_lip_asym",
)
UPDATE8_SPEC_PATCH = {
    "forehead_height": dict(p=0.55, sigma=0.078, mode="neg"),
    "forehead_width": dict(p=0.18, sigma=0.028, mode="pos"),
    "face_width": dict(p=0.28, sigma=0.020, mode="pos", wh_couple=False),
    "face_length": dict(p=0.28, sigma=0.018, mode="pos"),
    "nose_deviate": dict(p=0.55, sigma=0.048, mode="pos"),
    "mouth_corner_asym": dict(p=0.55, sigma=0.018, mode="pos"),
    "eye_asym_shift": dict(p=0.55, sigma=0.030, mode="signed"),
    "eye_asym_scale": dict(p=0.55, sigma=0.14, mode="neg"),
    "eye_asym_opening": dict(p=0.55, sigma=0.16, mode="neg"),
    "eye_tilt_asym": dict(p=0.55, sigma=0.030, mode="pos"),
}


def spec_as_update8(base=None):
    """Copy of spec with update8 strengths and update9-only axes turned off."""
    spec = {k: dict(v) for k, v in (base or DEFAULT_SPEC).items()}
    for k, tw in UPDATE8_SPEC_PATCH.items():
        # Replace (don't update) so leftover u9 keys like tail/wh_couple cannot leak.
        spec[k] = dict(tw)
    for k in UPDATE9_ONLY_AXES:
        if k in spec:
            spec[k] = dict(spec[k], p=0.0)
        else:
            spec[k] = dict(p=0.0, sigma=0.01, mode="pos")
    return spec


# Per-sample global severity tiers (update8). The underlying field is exactly
# update7 (same axes / sigmas / grouped clip). A single multiplier then scales
# the whole field so the dataset covers almost-unchanged, slightly uglier, and
# strongly uglier (= update7, multiplier ~1.0). Identity pairs (x=y) stay
# separate via --id-fraction and are not a tier.
TIER_NAMES = ("almost", "slight", "strong")
DEFAULT_TIER_PROBS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
DEFAULT_TIER_SCALES = {
    "almost": (0.12, 0.28),   # tiny warp, distinct from identity (0)
    "slight": (0.45, 0.70),   # clearly milder than update7
    "strong": (0.97, 1.03),   # ≈ update7; tight jitter only
}


def parse_tier_probs(values, n=3):
    """Normalize a length-n list of probabilities. None → default thirds."""
    if values is None:
        return tuple(DEFAULT_TIER_PROBS)
    xs = [float(v) for v in values]
    if len(xs) != n or any(v < 0 for v in xs) or sum(xs) <= 0:
        raise ValueError(f"--tier-probs needs {n} non-negative numbers that sum to > 0, got {values}")
    s = float(sum(xs))
    return tuple(v / s for v in xs)


def parse_tier_scales(values, names=TIER_NAMES):
    """Parse ['lo,hi', ...] or a dict into {name: (lo, hi)}."""
    if values is None:
        return {k: tuple(v) for k, v in DEFAULT_TIER_SCALES.items()}
    if isinstance(values, dict):
        out = {k: tuple(DEFAULT_TIER_SCALES[k]) for k in names}
        for k, v in values.items():
            if k not in out:
                continue
            if isinstance(v, (list, tuple)) and len(v) == 2:
                lo, hi = float(v[0]), float(v[1])
            else:
                raise ValueError(f"tier scale for {k} must be (lo, hi)")
            if hi < lo:
                lo, hi = hi, lo
            out[k] = (lo, hi)
        return out
    if len(values) != len(names):
        raise ValueError(f"--tier-scales needs {len(names)} lo,hi pairs, got {values}")
    out = {}
    for name, raw in zip(names, values):
        parts = [p.strip() for p in str(raw).replace("-", ",", 1).split(",")]
        if len(parts) != 2:
            raise ValueError(f"--tier-scales {name} must be lo,hi (got {raw!r})")
        lo, hi = float(parts[0]), float(parts[1])
        if hi < lo:
            lo, hi = hi, lo
        out[name] = (lo, hi)
    return out


def sample_severity_tier(rng, probs=None, scales=None, names=TIER_NAMES):
    """Return (tier_name, scale). The scale multiplies the already-clipped update7 field."""
    names = tuple(names)
    probs = parse_tier_probs(probs, n=len(names))
    scales = parse_tier_scales(scales, names)
    i = int(rng.choice(len(names), p=np.asarray(probs, float)))
    name = names[i]
    lo, hi = scales[name]
    scale = float(lo) if hi <= lo + 1e-12 else float(rng.uniform(lo, hi))
    return name, scale


def format_tier_settings(probs=None, scales=None, names=TIER_NAMES):
    probs = parse_tier_probs(probs, n=len(names))
    scales = parse_tier_scales(scales, names)
    bits = []
    for n, p in zip(names, probs):
        lo, hi = scales[n]
        bits.append(f"{n} {p:.0%} ×U[{lo:.2f},{hi:.2f}]")
    return ", ".join(bits)


# v8.4m male-only overrides (see CHANGELOG_v8.md "v8.4m"). Female settings are untouched.
# Sky t218u: male attractiveness is an inverted U on many axes (jaw too wide OR too narrow,
# chin/face too long OR too short, eyes too small OR too big). The GT is a celebrity, i.e. near
# the optimum, so the main male axes are TWO-SIDED around the GT ("bias_pos" + narrow_frac =
# share of the narrowing/shortening side). Male celebs already sit at the wide / strong-jaw end,
# Sky t232u: two-sided axes keep the SAME max magnitude on both sides (no pos_mult reduction);
# only eye enlargement keeps a smaller cap (reverse_scale).
MALE_SPEC_OVERRIDES = {
    # --- width (two-sided, same max both sides) ---
    "face_width":      dict(mode="bias_pos", narrow_frac=0.40),  # F: 88/12 widen; M: 60/40 widen/narrow
    "jaw_width":       dict(mode="bias_pos", narrow_frac=0.50),  # 50/50, equal max
    "chin_width":      dict(mode="bias_pos", narrow_frac=0.55),  # 45/55 widen/narrow; p/σ = female
    "gonial_angle":    dict(mode="bias_pos", narrow_frac=0.55),  # neg = soft/obtuse angle; pos = squarer
    # --- length (two-sided, same max both sides) ---
    "chin_length":     dict(mode="bias_pos", narrow_frac=0.50),  # short/weak chin AND long chin
    "chin_tip_length": dict(mode="bias_pos", narrow_frac=0.50),  # short OR long chin tip (p0.30 shared)
    "lower_face_scale": dict(mode="bias_pos", narrow_frac=0.40),  # heavy OR small lower third
    "face_length":     dict(mode="bias_pos", narrow_frac=0.30),                 # mostly too long; 30% too short (wide_short also exists)
    "chin_protrusion": dict(p=0.25),                                            # p0.50->0.25: projecting chin is masculine; keep real prognathism
    # --- eyes (two-sided; enlargement capped) ---
    "eye_width":       dict(reverse_frac=0.30, reverse_scale=0.55, lock_exempt=True),   # 30% bigger, max 0.55x of shrink max
    "eye_opening":     dict(reverse_frac=0.25, reverse_scale=0.50, lock_exempt=True),   # 25% wider-open, max 0.50x
    # --- brows ---
    "brow_eye_gap":    dict(mode="pos", p=0.35, sigma=0.024),  # brows up (unchanged from v8.4y male)
    "brow_arch":       dict(mode="neg"),                       # more arched / peaked (flat = masculine)
    # --- jaw flatten (lower p than female; amt already scales by jaw pointedness) ---
    "flat_jawline":    dict(p=0.15),                           # retract/blunt chin + boxy flare; lower p so men are not V-lined
    # --- v8.4m3 (Sky t236u) ---
    "eye_distance":    dict(mode="bias_pos", narrow_frac=0.35),  # wide-set 65 / close-set 35, same max both sides
    "forehead_height": dict(sigma=0.078),  # update12: taller forehead more often/stronger so the model shrinks a large forehead
    
}

# u14 female-only overrides (Sky t264u/t265u). Recursive inference kept shrinking jaw / chin /
# nose past the pretty point because these female axes were one-sided (bigger = uglier only), so
# the model never saw "too small -> grow back". Now ~30% of the draws on each axis go the other
# way at 0.7x the max of the ugly side (the ugly side's amount/max is unchanged; it is only drawn
# 70% of the time). face_width / cheek_width are already two-sided (bias_pos); only their narrow
# share rises 12% -> 30%. double_chin and flat_jawline stay one-sided. Applied ONLY in the female
# branch of spec_for_gender, so DEFAULT_SPEC ("all") and MALE (MALE_SPEC_OVERRIDES) are untouched.
# nostril_width is locked to "pos" by UPDATE3_LOCKS (and force_ala_widen); lock_exempt lets the
# reverse draw through, and sample_params turns off force_ala_widen for a reversed nostril_width.
FEMALE_U14_OVERRIDES = {
    "chin_width":        dict(reverse_frac=0.4, reverse_scale=1.0),
    "chin_length":       dict(reverse_frac=0.4, reverse_scale=1.0),
    "chin_tip_length":   dict(reverse_frac=0.4, reverse_scale=1.0),
    "lower_face_scale":  dict(reverse_frac=0.4, reverse_scale=1.0),
    "nostril_width":     dict(reverse_frac=0.4, reverse_scale=1.0, lock_exempt=True),
    "nose_tip_width":    dict(reverse_frac=0.4, reverse_scale=1.0),
    "nose_bridge_width": dict(reverse_frac=0.4, reverse_scale=1.0),
    "nose_length":       dict(reverse_frac=0.40, reverse_scale=1.0),
    "face_width":        dict(narrow_frac=0.40),   # was 0.12 (88/12 widen/narrow) -> 70/30
    "cheek_width":       dict(narrow_frac=0.40),   # was 0.12
}

# v8.4m3 male-only NEW axes (Sky t236u). Not in DEFAULT_SPEC, so female / "all" specs and their
# rng streams are untouched. Appended at the end of the male spec by spec_for_gender("male").
MALE_EXTRA_AXES = {
    # round, angle-less jaw: jaw contour (gonion -> chin) blended toward a U-shaped elliptic arc
    # anchored at 132/361 and the chin tip. Value = blend fraction (0..1), not fw.
    "jaw_rounding":    dict(p=0.35, sigma=2.0, mode="pos"),
    # M-shaped temple recession: hairline corners move up, central hairline stays
    "hairline_recede": dict(p=0.35, sigma=0.10, mode="pos"),
    # jowls / soft jaw-neck border: lateral jaw body + under-jaw tissue drop and flare (fw)
    "jowl_sag":        dict(p=0.25, sigma=0.065, mode="pos"),
}


def spec_for_gender(gender="all", base=None):
    """Copy of `base` (default DEFAULT_SPEC) with attractiveness-norm directions
    set per gender. Shared types (eye tilt, nose/philtrum length, alars, smaller
    eyes, thinner lips, …) stay the same. Gender-specific:

      female (uglier = less feminine): wider/squarer jaw, longer chin,
        lower/heavier brows (smaller brow–eye gap).
      male (uglier = less masculine): narrower/weaker jaw, receding/shorter
        chin, higher/more arched brows (larger brow–eye gap).
    """
    spec = {k: dict(v) for k, v in (base or DEFAULT_SPEC).items()}
    g = (gender or "all").lower()
    # jaw_width is bimodal (too wide AND too narrow are both uglier) for every gender.
    # chin is "bigger = uglier" (length + width) for every gender.
    # Only brows stay gender-specific (female down, male up).
    if g == "female":
        if "brow_eye_gap" in spec:
            spec["brow_eye_gap"].update(mode="neg", p=0.40, sigma=0.024)
        if "chin_length" in spec:
            # v8.4: mode only; p/sigma come from DEFAULT_SPEC (the old p0.45/σ0.055 override
            # silently undid the v8.4 chin tuning)
            spec["chin_length"].update(mode="pos")
        if "chin_width" in spec:
            spec["chin_width"].update(mode="pos", p=0.42, sigma=0.030)
        # u14: female two-sided chin / lower face / nose, more narrow face_width / cheek_width
        for k, upd in FEMALE_U14_OVERRIDES.items():
            if k in spec:
                spec[k].update(upd)
    elif g == "male":
        # v8.4m: male = separate model. The model learns the INVERSE of every warp, so any
        # warp that makes a man look more masculine/attractive here would teach the model to
        # feminize/weaken real men. Lower-face directions are flipped to the weak side;
        # everything else (eyes, nose frequencies, mouth, width, forehead, Bernoulli p gating,
        # far-side foreshorten) is the shared v8.4/v8.4y spec. p/sigma come from DEFAULT_SPEC
        # unless listed in MALE_SPEC_OVERRIDES.
        for k, upd in MALE_SPEC_OVERRIDES.items():
            if k in spec:
                spec[k].update(upd)
        # v8.4m3: male-only axes (idempotent: pipeline.py applies spec_for_gender again per job)
        for k, v in MALE_EXTRA_AXES.items():
            if k in spec:
                spec[k].update(v)
            else:
                spec[k] = dict(v)
    return spec


def _n_active_probs(support, peak=None):
    """Discrete distribution over `support`, peaked at `peak` (or the mid-range)."""
    xs = np.array(list(support), float)
    if peak is None:
        peak = 6.0 if 6 in support else float(xs.mean())
    span = max(float(xs.max() - xs.min()), 1.0)
    sigma = max(0.85, span / 3.0)
    w = np.exp(-0.5 * ((xs - peak) / sigma) ** 2)
    return w / w.sum()


def _natural_z(rng, mode, clip=2.0):
    """Mostly-moderate, occasionally-strong magnitude.

    70%: 0.45 + Beta(1.8, 2.2)*1.15  → mid-range visible change.
    30%: up to `clip` with a heavier tail. `bimodal` gets a random sign.
    """
    if rng.random() < 0.70:
        mag = 0.45 + float(rng.beta(1.8, 2.2)) * 1.15          # ~0.45–1.60, mean ~0.97
    else:
        mag = 0.80 + float(rng.beta(1.4, 1.8)) * max(float(clip) - 0.80, 0.8)
    mag = float(min(mag, float(clip)))
    if mode == "pos":
        return mag
    if mode == "neg":
        return -mag
    if mode == "bimodal":
        return mag if rng.random() < 0.5 else -mag
    if mode == "bias_pos":
        # pos_frac is stashed on the function by the caller (default 0.65)
        pf = float(getattr(_natural_z, "_pos_frac", 0.65) or 0.65)
        return mag if rng.random() < pf else -mag
    return float(np.clip(rng.normal(0.0, 0.55), -clip, clip))



def face_width_sample_limits(spec=None, sigma_scale=0.30, severity_hi=None, strength_clip=2.0):
    """Exact largest face_width values `sample_params` can produce, as (narrow_min, widen_max).

    Includes heavy tail, the v7 +55% high-z ramp, WIDTH_MAX_BOOST (0 in v8.1), and WIDTH_AMT_MAX.
    This is the *symmetric* dataset cap (the isolate 1.9 preview x 0.90). Asym samples may go up
    to WIDTH_ASYM_AMT_MAX — see that constant. Does not include width_follow / realism-clip / jac.
    """
    spec = spec or DEFAULT_SPEC
    s = dict(spec.get("face_width") or {})
    if severity_hi is None:
        severity_hi = float((SEVERITY_RANGES.get("natural") or (0.85, 1.15))[1])
    sigma = float(s.get("sigma") or 0.048)
    zmax = float(strength_clip)
    base = zmax * sigma * float(sigma_scale) * float(severity_hi)
    if s.get("tail") == "heavy":
        base *= float(s.get("tail_hi", 2.35))
    lo_z, hi_z = 0.85, max(zmax, 0.86)
    tt = float(np.clip((zmax - lo_z) / (hi_z - lo_z), 0.0, 1.0))
    tt = tt * tt * (3.0 - 2.0 * tt)
    raw = base * (1.0 + 0.55 * tt)
    t2 = float(np.clip((zmax - WIDTH_BOOST_LO_Z) / (max(hi_z, WIDTH_BOOST_LO_Z + 0.01) - WIDTH_BOOST_LO_Z), 0.0, 1.0))
    t2 = t2 * t2 * (3.0 - 2.0 * t2)
    widen = raw * (1.0 + WIDTH_MAX_BOOST * t2)
    narrow = -raw * (1.0 + WIDTH_MAX_BOOST * t2) if WIDTH_MAX_BOOST else -raw
    widen = min(widen, float(WIDTH_AMT_MAX))
    narrow = max(narrow, -float(WIDTH_AMT_MAX))
    return (round(float(narrow), 5), round(float(widen), 5))


def isolate_face_width_amt(sigma_scale=0.30, strength=1.9, sigma=None, spec=None):
    """Amount used by preview_u12 --isolate --force-strength (no tail, no ramps, no cap).

    amt = sigma * sigma_scale * 1.15 * strength.  Default strength 1.9 is the visual reference
    the v8.1 dataset cap is calibrated to (~0.90x), not a formula for the dataset max itself.
    """
    if sigma is None:
        sigma = float(((spec or DEFAULT_SPEC).get("face_width") or {}).get("sigma") or 0.048)
    return round(float(sigma) * float(sigma_scale) * 1.15 * float(strength), 5)




def effective_morph_scale(morph_scale=1.0):
    """User --morph-scale (default 1.0) times the designed DEFAULT_MORPH_SCALE (0.24)."""
    from .western_pop import DEFAULT_MORPH_SCALE
    return float(DEFAULT_MORPH_SCALE) * float(morph_scale)


def clip_morph_deltas(deltas, face_w_cap=None):
    """Clip morph face_w to ±WIDTH_AMT_MAX so the morph layer cannot out-widen the named cap."""
    if not deltas:
        return {} if not deltas else deltas
    cap = float(WIDTH_AMT_MAX if face_w_cap is None else face_w_cap)
    out = dict(deltas)
    if "face_w" in out:
        out["face_w"] = round(float(np.clip(float(out["face_w"]), -cap, cap)), 5)
    return out


def sample_dataset_morph(rng, morph_scale=1.0, occ=None, clip=None, face_w_cap=None):
    """Same morph draw the dataset uses: effective scale, dataset occupancy, face_w cap."""
    from .western_pop import sample_morph_deltas, DEFAULT_MORPH_P, DEFAULT_MORPH_CLIP
    deltas = sample_morph_deltas(
        rng,
        scale=effective_morph_scale(morph_scale),
        occ=DEFAULT_MORPH_P if occ is None else float(occ),
        clip=DEFAULT_MORPH_CLIP if clip is None else float(clip),
    )
    return clip_morph_deltas(deltas, face_w_cap=face_w_cap)


# Less-attractive signs for --force-max morph preview (match named-axis conventions).
MORPH_UGLY_SIGN = {
    "face_w": 1.0, "face_h": 1.0, "midface": 1.0, "philtrum": 1.0, "chin_len": 1.0,
    "jaw_w": 1.0, "eye_w": -1.0, "eye_dist": 1.0, "temple_gap": 1.0,
    "nose_w": 1.0, "nose_len": 1.0, "mouth_w": -1.0, "eye_tilt": 1.0, "gonial": 1.0,
}


def morph_trait_maxima(morph_scale=1.0, clip=None, face_w_cap=None):
    """Unsigned per-trait max at z=clip with effective scale (DEFAULT_MORPH_SCALE * morph_scale)."""
    from .western_pop import POP_TRAITS, DEFAULT_MORPH_CLIP
    z = float(DEFAULT_MORPH_CLIP if clip is None else clip)
    scale = effective_morph_scale(morph_scale)
    cap = float(WIDTH_AMT_MAX if face_w_cap is None else face_w_cap)
    out = {}
    for name, s in POP_TRAITS.items():
        if s["kind"] == "deg":
            m = z * float(s["sd_deg"]) * float(s.get("mult", 1.0)) * scale
        else:
            m = z * float(s["cv"]) * float(s.get("mult", 1.0)) * scale
        if name == "face_w":
            m = min(m, cap)
        out[name] = round(float(m), 5)
    return out


def morph_deltas_at_max(morph_scale=1.0, clip=None, face_w_cap=None, signs=None):
    """Every morph trait on at z=clip, ugly signs, corrected scale, face_w clipped."""
    maxima = morph_trait_maxima(morph_scale, clip=clip, face_w_cap=face_w_cap)
    signs = signs or MORPH_UGLY_SIGN
    return {name: round(float(signs.get(name, 1.0)) * float(m), 5) for name, m in maxima.items()}


def axis_sample_max(key, spec=None, sigma_scale=0.30, severity_hi=None, strength_clip=2.0,
                    force_sign=None):
    """Largest values `sample_params` can produce for one named axis, as (lo, hi).

    Same ingredients as the sampler at its extremes: z = strength_clip, natural
    severity high end, heavy-tail tail_hi, face_width ramps, then WIDTH_AMT_MAX /
    FLAT_JAW_AMT_MAX and reverse_scale (skipped when `force_sign` locks the key).
    Does not include realism-clip, jacobian, aspect-mode damping, or competing-axis
    damp (those only shrink amounts). Asym face_width may still go to
    WIDTH_ASYM_AMT_MAX; this helper reports the symmetric cap. For region_morph
    use morph_trait_maxima() instead.
    """
    if key == "region_morph":
        raise ValueError("region_morph has per-trait maxima; use morph_trait_maxima()")
    spec = spec or DEFAULT_SPEC
    s0 = dict(spec.get(key) or {})
    if s0.get("lock_exempt") and force_sign and key in force_sign:
        force_sign = {k: v for k, v in force_sign.items() if k != key}
    lo, hi = _axis_sample_max_raw(key, spec, sigma_scale, severity_hi, strength_clip, force_sign)
    # v8.4m asymmetric side caps (see sample_params)
    return (round(float(lo) * float(s0.get("neg_mult", 1.0)), 5),
            round(float(hi) * float(s0.get("pos_mult", 1.0)), 5))


def _axis_sample_max_raw(key, spec, sigma_scale, severity_hi, strength_clip, force_sign):
    if severity_hi is None:
        severity_hi = float((SEVERITY_RANGES.get("natural") or (0.85, 1.15))[1])
    if key not in spec:
        raise KeyError(f"unknown axis {key}")
    s = dict(spec.get(key) or {})
    mode = s.get("mode", "signed")
    if force_sign and key in force_sign:
        mode = force_sign[key]
    sigma = float(s.get("sigma") or 0.0)
    zmax = float(strength_clip)
    base = zmax * sigma * float(sigma_scale) * float(severity_hi)
    if s.get("tail") == "heavy":
        base *= float(s.get("tail_hi", 2.35))
    if key == "face_width":
        return face_width_sample_limits(spec, sigma_scale=sigma_scale,
                                        severity_hi=severity_hi, strength_clip=strength_clip)
    mag = float(base)
    if key == "flat_jawline":
        mag = min(mag, float(FLAT_JAW_AMT_MAX))
        return (0.0, round(mag, 5))
    if key == "nose_deviate":
        mag = min(mag, float(NOSE_DEVIATE_AMT_MAX))
        return (0.0, round(mag, 5))
    if key == "jaw_rounding":
        mag = min(mag, float(JAW_ROUND_AMT_MAX))
        return (0.0, round(mag, 5))
    locked = bool(force_sign and key in force_sign)
    rf = s.get("reverse_frac")
    rs = s.get("reverse_scale")
    can_reverse = (mode in ("pos", "neg") and not locked and rf is not None and float(rf) > 0)
    rev_mag = (mag * float(rs if rs is not None else 1.0)) if can_reverse else None
    if mode == "pos":
        lo = -rev_mag if rev_mag is not None else 0.0
        hi = mag
    elif mode == "neg":
        lo = -mag
        hi = rev_mag if rev_mag is not None else 0.0
    else:
        lo, hi = -mag, mag
    # sample_params face_aspect_mode "wide_short" flips face_length to -abs when
    # face_width.wh_couple is on (natural default). The max magnitude is unchanged.
    if key == "face_length" and (spec.get("face_width") or {}).get("wh_couple"):
        lo, hi = -mag, mag
    return (round(float(lo), 5), round(float(hi), 5))


def axis_force_max_amt(key, spec=None, sigma_scale=0.30, sign="+", **kw):
    """Signed dataset-maximum amount to use in a --force-max preview of `key`.

    `sign` is used for two-sided axes (face_width, signed, bimodal, bias_pos):
    '+' takes hi, '-' takes lo. One-sided pos/neg axes always use their ugly
    direction (hi for pos, lo for neg) unless a reverse side exists and sign='-'.
    """
    lo, hi = axis_sample_max(key, spec, sigma_scale=sigma_scale, **kw)
    spec = spec or DEFAULT_SPEC
    mode = (spec.get(key) or {}).get("mode", "signed")
    fs = kw.get("force_sign") or {}
    if fs and key in fs:
        mode = fs[key]
    want_neg = str(sign) in ("-", "neg", "narrow")
    # v8.4m: male eye_width / eye_opening are two-sided (capped enlargement); '+' shows that side
    if (spec.get(key) or {}).get("lock_exempt") and mode == "neg" and str(sign) in ("+", "pos") and hi > 0:
        return hi
    if mode == "neg" and not want_neg:
        return lo
    if mode == "pos" and want_neg:
        return lo  # 0 unless reverse is allowed
    return lo if want_neg else hi


def dataset_axis_max_table(spec=None, sigma_scale=0.30, severity_hi=None, strength_clip=2.0,
                           force_sign=None):
    """(lo, hi) for every named axis in `spec`, plus morph_trait_maxima under 'region_morph'."""
    spec = spec or DEFAULT_SPEC
    out = {}
    for key in spec:
        out[key] = axis_sample_max(key, spec, sigma_scale=sigma_scale, severity_hi=severity_hi,
                                   strength_clip=strength_clip, force_sign=force_sign)
    out["region_morph"] = morph_trait_maxima()
    return out


def parse_width_asym_tier_probs(values=None):
    """Normalise (mild, strong, extreme) probabilities. None -> DEFAULT_WIDTH_ASYM_TIER_PROBS."""
    if values is None:
        return tuple(DEFAULT_WIDTH_ASYM_TIER_PROBS)
    xs = [float(v) for v in values]
    if len(xs) != len(WIDTH_ASYM_TIERS) or any(v < 0 for v in xs) or sum(xs) <= 0:
        raise ValueError(f"width asym tier probs need {len(WIDTH_ASYM_TIERS)} non-negative numbers, got {values}")
    t = float(sum(xs))
    return tuple(v / t for v in xs)


def sample_params(rng, spec=None, severity=1.0, p_scale=1.0, clip=2.0,
                  min_active=2, max_active=6, peak_active=None, gender="",
                  reverse_frac=0.0, reverse_scale=0.5, force_sign=None,
                  sample_all=False, sigma_scale=1.0, strength_clip=2.0,
                  morph_scale=1.0, width_asym_prob=0.18, width_asym_tier_probs=None):
    """Sample distortion amounts.

    Default (sample_all=False): pick n types then a clipped-gaussian amount.
    sample_all=True (`natural`/`ugly`): v8.4: every axis is switched on independently
    with probability p * p_scale (Bernoulli); an axis that is on gets its own
    mostly-weak Beta strength (a few come out strong). (v8.3c and earlier turned
    every p>0 axis on in every sample.)

    `reverse_frac`: for one-sided types, with this probability flip to the
    opposite of the 'ugly' direction, at `reverse_scale`. Forced signs are
    never reversed. Natural default is 0.
    """
    spec = spec or DEFAULT_SPEC
    force_sign = dict(force_sign or {})
    # v8.4m: an axis marked lock_exempt (male eye_width / eye_opening) is two-sided even when
    # --force-sign / UPDATE3_LOCKS lock it. No DEFAULT_SPEC / female axis has this key.
    force_sign = {k: v for k, v in force_sign.items() if not (spec.get(k) or {}).get("lock_exempt")}
    P = {k: 0.0 for k in spec}
    P["eye_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["eye_tilt_side"] = "right" if rng.random() < 0.5 else "left"
    P["face_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["nose_deviate_side"] = "right" if rng.random() < 0.5 else "left"
    P["nose_ala_side"] = "right" if rng.random() < 0.5 else "left"
    P["brow_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["mouth_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["chin_shift_side"] = "right" if rng.random() < 0.5 else "left"
    P["mouth_shift_side"] = "right" if rng.random() < 0.5 else "left"
    P["upper_lip_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["nose_tilt_side"] = "right" if rng.random() < 0.5 else "left"
    _thirds = ("forehead", "mid", "lower")
    P["thirds_long"] = str(rng.choice(_thirds))
    P["thirds_short"] = str(rng.choice([s for s in _thirds if s != P["thirds_long"]]))
    P["face_aspect_mode"] = "none"
    P["cheek_puff_side"] = "right" if rng.random() < 0.5 else "left"
    P["cheek_puff_asym"] = round(float(min(0.20, abs(rng.normal()) * 0.08)), 4)
    P["bilat_side"] = "right" if rng.random() < 0.5 else "left"
    P["bilat_asym"] = round(float(min(0.18, abs(rng.normal()) * 0.07)), 4)
    P["lf_warp_seed"] = int(rng.integers(0, 2**31 - 1))
    P["gender"] = (gender or "")
    # small random mix over 3 latent "ordinary" modes (used if a PCA prior is present)
    P["ordinary_pca"] = [round(float(np.clip(rng.normal(), -2, 2)), 4) for _ in range(3)]
    keys = list(spec)
    if sample_all:
        # v8.4: every axis is a Bernoulli(p * p_scale) draw (v8.3c and earlier turned
        # on EVERY axis with p>0 in every sample and only used p for flat_jawline).
        # independent_p axes (flat_jawline) are drawn in the block below.
        active = []
        for k in keys:
            if spec[k].get("independent_p"):
                continue
            p_k = float(spec[k].get("p", 0) or 0) * float(p_scale)
            if p_k > 0 and rng.random() < min(p_k, 1.0):
                active.append(k)
    else:
        n_lo, n_hi = int(min_active), int(max(min_active, max_active))
        n_hi = min(n_hi, len(keys))
        support = list(range(max(n_lo, 1), n_hi + 1))
        w = _n_active_probs(support, peak_active)
        n_active = int(rng.choice(support, p=w))
        weights = np.array([max(spec[k]["p"] * p_scale, 1e-6) for k in keys], float)
        weights = weights / weights.sum()
        chosen, avail, aw = [], list(range(len(keys))), weights.copy()
        for _ in range(n_active):
            aw = aw / aw.sum()
            i = int(rng.choice(len(avail), p=aw))
            chosen.append(avail.pop(i))
            aw = np.delete(aw, i)
        active = [keys[i] for i in chosen]
    # Bernoulli axes (flat_jawline): force on/off by their own p in both modes.
    for k in keys:
        if not spec[k].get("independent_p"):
            continue
        p_k = float(spec[k].get("p", 0) or 0) * float(p_scale)
        on = p_k > 0 and rng.random() < p_k
        if on and k not in active:
            active.append(k)
        elif (not on) and k in active:
            active = [x for x in active if x != k]
    for k in active:
        s = spec[k]
        mode = s.get("mode", "signed")
        pos_frac = 1.0 - float(s["narrow_frac"]) if s.get("narrow_frac") is not None else 0.65
        if sample_all:
            _natural_z._pos_frac = pos_frac
            z = _natural_z(rng, mode, clip=strength_clip)
        else:
            z = float(np.clip(rng.normal(), -clip, clip))
            if mode == "pos":
                z = abs(z)
            elif mode == "neg":
                z = -abs(z)
            elif mode == "bimodal":
                z = abs(z) if rng.random() < 0.5 else -abs(z)
            elif mode == "bias_pos":
                z = abs(z) if rng.random() < pos_frac else -abs(z)
        val = z * s["sigma"] * float(sigma_scale) * severity
        # occasional heavy tail (e.g. obesity-level double chin), still realism-clipped later
        # face_width uses a stronger tail so the cap/p90 rises ~50% without lifting the mid much
        if s.get("tail") == "heavy" and rng.random() < float(s.get("tail_p", 0.22)):
            lo = float(s.get("tail_lo", 1.7))
            hi = float(s.get("tail_hi", 2.35))
            val *= float(rng.uniform(lo, hi))
        # update12b: raise the face_width *cap* ~50% without lifting typical mid-range
        # amounts much. Boost ramps from 0 at z≈0.85 to +55% at the strength clip.
        if k == "face_width":
            zabs = abs(float(z))
            lo_z, hi_z = 0.85, max(float(strength_clip if sample_all else clip), 0.86)
            tt = float(np.clip((zabs - lo_z) / (hi_z - lo_z), 0.0, 1.0))
            tt = tt * tt * (3.0 - 2.0 * tt)
            val *= (1.0 + 0.55 * tt)
            # v8: upper-tail only, +WIDTH_MAX_BOOST (50%) at the top; |z| < WIDTH_BOOST_LO_Z untouched
            hz = max(float(strength_clip if sample_all else clip), WIDTH_BOOST_LO_Z + 0.01)
            t2 = float(np.clip((zabs - WIDTH_BOOST_LO_Z) / (hz - WIDTH_BOOST_LO_Z), 0.0, 1.0))
            t2 = t2 * t2 * (3.0 - 2.0 * t2)
            if val > 0:     # widening only; narrowing is bounded by an inner-compression limit and stays as in v7
                val *= (1.0 + WIDTH_MAX_BOOST * t2)
        reversed_k = False
        # per-axis reverse (spec.reverse_frac wins; else the global flag).
        # skipped for two-sided/bimodal types and for keys locked by --force-sign.
        rf = s["reverse_frac"] if s.get("reverse_frac") is not None else reverse_frac
        rs = s["reverse_scale"] if s.get("reverse_scale") is not None else reverse_scale
        if (mode in ("pos", "neg")
                and mode not in ("bias_pos", "bimodal", "signed")
                and k not in force_sign
                and rf and float(rf) > 0
                and rng.random() < float(rf)):
            val = -val * float(rs)
            reversed_k = True
        P[k] = round(float(val), 5)
        if k == "flat_jawline":
            P[k] = round(float(np.clip(P[k], 0.0, float(FLAT_JAW_AMT_MAX))), 5)
        if k == "nose_deviate":
            P[k] = round(float(np.clip(P[k], -float(NOSE_DEVIATE_AMT_MAX), float(NOSE_DEVIATE_AMT_MAX))), 5)
        if k == "jaw_rounding":
            P[k] = round(float(np.clip(P[k], 0.0, float(JAW_ROUND_AMT_MAX))), 5)
        if reversed_k:
            P.setdefault("reversed", []).append(k)
    # v8.4m3 (male only; female specs have no jaw_rounding key, so nothing below runs for them)
    if float(P.get("jaw_rounding") or 0) > 0:
        _resolve_jaw_rounding_conflicts(P)
        if not float(P.get("jaw_rounding") or 0) > 0:
            active = [x for x in active if x != "jaw_rounding"]
    if float(P.get("flat_jawline") or 0) > 0:
        _damp_competing_flat_jawline(P)
        P["flat_jawline"] = round(float(np.clip(P["flat_jawline"], 0.0, float(FLAT_JAW_AMT_MAX))), 5)
    # Optional hard locks from --force-sign (e.g. nostril_width=+ never shrinks).
    for k, mode in force_sign.items():
        if k in P and mode == "pos":
            P[k] = abs(float(P[k]))
        elif k in P and mode == "neg":
            P[k] = -abs(float(P[k]))
    P["active"] = active
    P["severity"] = round(float(severity), 4)
    # v8.4m3: male forehead_height uses the "shift" profile (no rng; key absent for female)
    fh_prof = (spec.get("forehead_height") or {}).get("profile")
    if fh_prof:
        P["forehead_profile"] = str(fh_prof)
    # update3 default: widen alae whenever the (possibly forced) mode is pos
    ala_mode = force_sign.get("nostril_width") or (spec.get("nostril_width") or {}).get("mode")
    # u14: a reversed (narrowed) nostril_width must not be flipped back to widening by abs() /
    # _enforce_alae_non_narrowing. Only possible when the axis is lock_exempt (female u14).
    P["force_ala_widen"] = bool(ala_mode == "pos") and "nostril_width" not in (P.get("reversed") or [])
    P["force_sign"] = {k: force_sign[k] for k in force_sign}
    P["sample_all"] = bool(sample_all)
    P["morph_scale"] = float(morph_scale)
    P["width_asym_prob"] = float(width_asym_prob)
    if "reversed" not in P:
        P["reversed"] = []
    # update9: sample length and width jointly so the model sees wide-only,
    # long-only, both, and wide-and-short faces. Gated on face_width.wh_couple
    # so an update8-compat spec (no flag) is unchanged.
    # v8.4: face_width is now a Bernoulli axis. The width/length coupling modes only apply
    # to samples where width is actually on; width-off samples keep their independently
    # drawn vertical axes (face_aspect_mode="none").
    if (sample_all and (spec.get("face_width") or {}).get("wh_couple")
            and abs(float(P.get("face_width") or 0.0)) > 1e-8):
        mode = str(rng.choice(["wide_only", "long_only", "both", "wide_short"]))
        P["face_aspect_mode"] = mode
        fw_v = float(P.get("face_width") or 0.0)
        fl_v = float(P.get("face_length") or 0.0)
        # forehead_* stay out of this damp: Sky wants large/wide-forehead
        # enlargement to remain frequent even when the sample is width-led.
        vert = ("face_length", "face_thirds", "lower_face_scale", "midface_length")
        if mode == "wide_only":
            # keep sign: width-led can be a narrowing as well as a widening
            P["face_width"] = fw_v
            for k in vert:
                if k in P:
                    P[k] = round(0.20 * float(P.get(k) or 0.0), 5)
        elif mode == "long_only":
            # was 0.15: almost erased width in 25% of samples (height-only look)
            P["face_width"] = round(0.50 * fw_v, 5)
        elif mode == "wide_short":
            P["face_width"] = fw_v  # keep sign (narrow+short is a real combination)
            P["face_length"] = -abs(fl_v)
            for k in vert:
                if k == "face_length":
                    continue
                if k in P:
                    P[k] = round(0.25 * float(P.get(k) or 0.0), 5)
        # "both": leave the independently drawn positive width and length
    # update12: when the face is widened/narrowed, features follow part-way
    # (not 100% — leftover mismatch is also a real look the model should see).
    if abs(float(P.get("face_width") or 0.0)) > 1e-8:
        from .western_pop import sample_width_follow
        P["width_follow"] = sample_width_follow(rng)
        # Occasional left/right width imbalance (default 18% of samples) so the model also
        # learns to even out a lopsided cheek/jaw/outline. v8: three severity tiers.
        ap = float(P.get("width_asym_prob", 0.18) or 0.0)
        if ap > 0 and rng.random() < ap:
            probs = parse_width_asym_tier_probs(width_asym_tier_probs)
            tier = WIDTH_ASYM_TIERS[int(rng.choice(len(WIDTH_ASYM_TIERS), p=np.asarray(probs, float)))]
            lo, hi = WIDTH_ASYM_WEAK_MUL[tier]
            weak = float(lo) if hi <= lo + 1e-12 else float(rng.uniform(lo, hi))
            floor = float(rng.uniform(*WIDTH_ASYM_MIN_AMT))
            fw_v = float(P.get("face_width") or 0.0)
            P["width_asym_floor"] = round(floor, 4)
            P["face_width"] = round(float(np.sign(fw_v) or 1.0) * min(WIDTH_ASYM_AMT_MAX, max(abs(fw_v), floor)), 5)
            P["width_asym_tier"] = tier
            P["width_asym_weak_mul"] = round(weak, 4)
            P["width_asym"] = round(1.0 - weak, 4)          # legacy-style "how unbalanced" (0 = symmetric)
            P["width_asym_side"] = "right" if rng.random() < 0.5 else "left"   # = dominant side
        else:
            P["width_asym"] = 0.0
            P["width_asym_tier"] = "none"
            P["width_asym_weak_mul"] = 1.0
            P["width_asym_floor"] = 0.0
            P["width_asym_side"] = "left"
    else:
        P["width_follow"] = 0.0
        P["width_asym"] = 0.0
        P["width_asym_tier"] = "none"
        P["width_asym_weak_mul"] = 1.0
        P["width_asym_floor"] = 0.0
        P["width_asym_side"] = "left"
    # v8.1: cap |face_width| so the dataset max cannot exceed ~0.90x the isolate 1.9 preview.
    # Asym samples may go up to WIDTH_ASYM_AMT_MAX (slightly below the 1.9 asym-strong preview).
    fw = float(P.get("face_width") or 0.0)
    cap = WIDTH_ASYM_AMT_MAX if (P.get("width_asym_tier") or "none") not in ("none", "", None) else WIDTH_AMT_MAX
    if abs(fw) > cap:
        P["face_width"] = round((1.0 if fw >= 0 else -1.0) * cap, 5)
    # v8.4m: asymmetric two-sided caps (male). pos_mult / neg_mult scale the FINAL value on that
    # side (after all caps), so e.g. jaw widening tops out at pos_mult x the narrowing max.
    # Only axes that carry these keys are touched (none in DEFAULT_SPEC / female).
    for k in active:
        s_k = spec.get(k) or {}
        if "pos_mult" in s_k or "neg_mult" in s_k:
            v = float(P.get(k) or 0.0)
            m = float(s_k.get("pos_mult", 1.0)) if v > 0 else float(s_k.get("neg_mult", 1.0))
            P[k] = round(v * m, 5)
    # Moderate generic proportion/angle layer (Western pop envelope, conservative scale).
    if P.get("sample_all") and float(P.get("morph_scale", 1.0) or 0) > 0:
        P["morph_deltas"] = sample_dataset_morph(rng, morph_scale=float(P.get("morph_scale", 1.0)))
        if P["morph_deltas"] and "region_morph" not in (P.get("active") or []):
            P.setdefault("active", [])
            if isinstance(P["active"], list):
                P["active"] = list(P["active"]) + ["region_morph"]
    return P


# ---------------------------------------------------------------------------------- geometry
def face_geometry(lm):
    """Derive measurement frame (all in output pixels) from the 478 landmarks of the aligned y."""
    L = lm.astype(np.float64)
    g = {}
    g["fw"] = abs(L[IDX["L_EAR"], 0] - L[IDX["R_EAR"], 0])
    g["cx"] = (L[IDX["L_EAR"], 0] + L[IDX["R_EAR"], 0]) / 2
    g["fh"] = np.linalg.norm(L[IDX["FOREHEAD_TOP"]] - L[IDX["CHIN"]])
    g["eye_c"], g["eye_w"] = {}, {}
    for side in ("right", "left"):
        pts = L[GROUPS[f"{side}_eye"]]
        g["eye_c"][side] = L[GROUPS[f"{side}_iris"][0]] * 0.5 + pts.mean(0) * 0.5
        g["eye_w"][side] = pts[:, 0].max() - pts[:, 0].min()
    ra, la = L[GROUPS["right_ala"]], L[GROUPS["left_ala"]]
    g["nose_w"] = la[:, 0].max() - ra[:, 0].min()
    g["nose_c"] = np.array([(ra[:, 0].min() + la[:, 0].max()) / 2,
                            L[GROUPS["nose_base"], 1].mean() - 0.1 * g["nose_w"]])
    g["nose_tip"] = L[IDX["NOSE_TIP"]]
    g["subnasale"] = L[IDX["SUBNASALE"]]
    g["mouth_c"] = (L[IDX["MOUTH_R"]] + L[IDX["MOUTH_L"]]) / 2
    g["mouth_w"] = abs(L[IDX["MOUTH_L"], 0] - L[IDX["MOUTH_R"], 0])
    g["lip_h"] = abs(L[IDX["LIP_LOW"], 1] - L[IDX["LIP_UP"], 1])
    g["lip_mid"] = (L[IDX["LIP_UP"]] + L[IDX["LIP_LOW"]]) / 2
    g["philtrum_h"] = abs(L[IDX["LIP_UP"], 1] - L[IDX["SUBNASALE"], 1])
    g["eye_line"] = 0.5 * (g["eye_c"]["right"][1] + g["eye_c"]["left"][1])
    g["L"] = L
    return g


def _grid(size, G):
    h = size / G
    xs = (np.arange(G) + 0.5) * h - 0.5
    X, Y = np.meshgrid(xs, xs)
    return X.astype(np.float64), Y.astype(np.float64), h


def _gauss(X, Y, c, sx, sy):
    return np.exp(-0.5 * (((X - c[0]) / sx) ** 2 + ((Y - c[1]) / sy) ** 2))


def _scale_about(d, X, Y, c, fx, fy, sx, sy):
    w = _gauss(X, Y, c, sx, sy)
    d[..., 0] += w * (X - c[0]) * fx
    d[..., 1] += w * (Y - c[1]) * fy


def _translate(d, X, Y, c, t, sx, sy):
    w = _gauss(X, Y, c, sx, sy)
    d[..., 0] += w * t[0]
    d[..., 1] += w * t[1]


def _kernel_reg(d, X, Y, pts, vecs, sigma, w0=0.15):
    """Gaussian-kernel regression of vectors at control points (zero vectors = anchors).
    Decays to 0 away from all control points (w0 acts as a zero-displacement background anchor)."""
    K = np.exp(-(((X[..., None] - pts[:, 0]) ** 2 + (Y[..., None] - pts[:, 1]) ** 2)) / (2 * sigma ** 2))
    den = K.sum(-1) + w0
    d += (K @ vecs) / den[..., None]


# profile of how strongly each jawline point is pushed (mirror symmetric, ear ... chin ... ear)
_JAW_W = {93: 0.25, 132: 0.7, 58: 1.0, 172: 1.0, 136: 0.9, 150: 0.65, 149: 0.4, 176: 0.2, 148: 0.05}
_CHIN_W = {176: 0.45, 148: 0.85, 152: 1.0, 377: 0.85, 400: 0.45, 149: 0.15, 378: 0.15}
_JAW_MIRROR = {323: 93, 361: 132, 288: 58, 397: 172, 365: 136, 379: 150, 378: 149, 400: 176, 377: 148}

_SIDE_KEYS = {
    "eye_asym_side": "left",
    "eye_tilt_side": "left",
    "face_asym_side": "left",
    "nose_deviate_side": "left",
}


def _p(P, k, default=0.0):
    return P.get(k, default) or 0.0


def build_field(g, P, size, G=None, fh_factor=0.5):
    """Sum of smooth local warps -> restoration flow d (G,G,2) in output px."""
    G = G or size // 2
    X, Y, h = _grid(size, G)
    d = np.zeros((G, G, 2), np.float64)
    fw, L = g["fw"], g["L"]
    cx = g["cx"]

    # ----- eyes: independent width / height / distance / vertical / asymmetry -----
    # eye_size is a legacy combined scale (fx=0.6 sc, fy=sc). natural uses eye_width + eye_opening.
    for side in ("right", "left"):
        c, ew = g["eye_c"][side], g["eye_w"][side]
        out = -1.0 if side == "right" else 1.0
        if _p(P, "eye_distance"):
            _translate(d, X, Y, c, (out * P["eye_distance"] * fw / 2, 0.0), 0.8 * ew, 0.7 * ew)
        if _p(P, "eye_vertical"):
            _translate(d, X, Y, c, (0.0, P["eye_vertical"] * fw), 0.85 * ew, 0.75 * ew)
        if _p(P, "eye_asym_shift") and P.get("eye_asym_side", "left") == side:
            _translate(d, X, Y, c, (0.0, P["eye_asym_shift"] * fw), 0.7 * ew, 0.6 * ew)
        asym = _p(P, "eye_asym_scale") if P.get("eye_asym_side", "left") == side else 0.0
        open_as = _p(P, "eye_asym_opening") if P.get("eye_asym_side", "left") == side else 0.0
        wx = _p(P, "eye_width") + 0.6 * _p(P, "eye_size") + asym
        hy = _p(P, "eye_opening") + _p(P, "eye_height") + _p(P, "eye_size") + 0.5 * asym + open_as
        if P.get("bilat_asym") and side == P.get("bilat_side"):
            mul = 1.0 + float(P.get("bilat_asym") or 0)
            wx, hy = wx * mul, hy * mul
        if wx:
            _scale_about(d, X, Y, c, wx, 0.0, 0.70 * ew, 0.55 * ew)
        if hy:
            _scale_about(d, X, Y, c, 0.12 * hy, hy, 0.65 * ew, 0.55 * ew)

    # ----- canthal tilt (outer corners droop); optional per-eye extra -----
    tilt_both = _p(P, "eye_tilt")
    tilt_extra = _p(P, "eye_tilt_asym")
    if tilt_both or tilt_extra:
        for side in ("right", "left"):
            amt = tilt_both + (tilt_extra if P.get("eye_tilt_side", "left") == side else 0.0)
            if amt:
                _apply_eye_tilt(d, X, Y, g, side, amt * fw)

    # ----- brow–eye gap (signed: + = brows move up, larger gap) -----
    if _p(P, "brow_eye_gap"):
        _apply_brow_eye_gap(d, X, Y, g, P["brow_eye_gap"] * fw)
    if _p(P, "brow_tilt"):
        _apply_brow_tilt(d, X, Y, g, P["brow_tilt"] * fw)
    if _p(P, "brow_arch"):
        _apply_brow_arch(d, X, Y, g, P["brow_arch"] * fw)
    if _p(P, "brow_height_asym"):
        _apply_brow_height_asym(d, X, Y, g, P["brow_height_asym"] * fw,
                                P.get("brow_asym_side", "left"))

    # ----- nose: length, alar width, tip width, deviation -----
    nw = g["nose_w"]
    if _p(P, "nostril_width"):
        nw_amt = float(P["nostril_width"])
        if P.get("force_ala_widen") or (P.get("force_sign") or {}).get("nostril_width") == "pos":
            nw_amt = abs(nw_amt)
        _scale_about(d, X, Y, g["nose_c"], nw_amt, 0.3 * nw_amt,
                     0.65 * nw, 0.45 * nw)
    if _p(P, "nose_length"):
        _translate(d, X, Y, g["nose_c"], (0.0, P["nose_length"] * fw), 0.55 * nw, 0.60 * nw)
    if _p(P, "nose_vertical"):
        _translate(d, X, Y, g["nose_c"], (0.0, P["nose_vertical"] * fw), 0.70 * nw, 0.85 * nw)
    if _p(P, "nose_tip_width"):
        nt_amt = float(P["nose_tip_width"])
        if (P.get("force_sign") or {}).get("nose_tip_width") == "pos":
            nt_amt = abs(nt_amt)
        _scale_about(d, X, Y, g["nose_tip"], nt_amt, 0.15 * nt_amt,
                     0.38 * nw, 0.32 * nw)
    if _p(P, "nose_deviate"):
        _apply_nose_deviate(d, X, Y, g, P["nose_deviate"] * fw,
                            P.get("nose_deviate_side", "left"))
    if _p(P, "nose_axis_tilt"):
        _apply_nose_axis_tilt(d, X, Y, g, P["nose_axis_tilt"] * fw,
                              P.get("nose_tilt_side") or P.get("nose_deviate_side", "left"))
    if _p(P, "nose_ala_asym"):
        _apply_nose_ala_asym(d, X, Y, g, P["nose_ala_asym"],
                             P.get("nose_ala_side", "left"))

    # ----- midface length (eyes-to-mouth longer) -----
    if _p(P, "midface_length"):
        _apply_midface(d, X, Y, g, P["midface_length"] * fw)

    # ----- philtrum longer (mouth/upper lip down, nose fixed) -----
    if _p(P, "philtrum_length"):
        _apply_philtrum(d, X, Y, g, P["philtrum_length"] * fw)

    # ----- mouth narrower, lips thinner -----
    if _p(P, "mouth_width"):
        mw = g["mouth_w"]
        _scale_about(d, X, Y, g["mouth_c"], P["mouth_width"], 0.0, 1.0 * mw, 0.5 * mw)
    if _p(P, "lips_thin"):
        lh = max(g["lip_h"], 0.02 * fw)
        # pos value = amount of thinning → negative vertical scale
        _scale_about(d, X, Y, g["lip_mid"], 0.12 * P["lips_thin"], -P["lips_thin"],
                     0.75 * g["mouth_w"], 0.70 * lh)

    # ----- jaw / chin / cheeks / one-sided face asymmetry (one kernel) -----
    if any(_p(P, k) for k in ("jaw_width", "cheek_width", "face_asymmetry")):
        _apply_lower_face(d, X, Y, g,
                          jaw=_p(P, "jaw_width"), chin=0.0,
                          cheek=_p(P, "cheek_width"), asym=_p(P, "face_asymmetry"),
                          asym_side=P.get("face_asym_side", "left"))
    if _p(P, "chin_length") or _p(P, "midface_length") or _p(P, "philtrum_length") or _p(P, "mouth_vertical"):
        # Midface/philtrum/mouth-vertical drop the mouth. Add that drop to the
        # chin motion so measured chin_len grows instead of shrinking.
        mouth_drop = (abs(_p(P, "midface_length")) + abs(_p(P, "philtrum_length"))
                      + abs(_p(P, "mouth_vertical")))
        _apply_chin_lengthen(d, X, Y, g, (_p(P, "chin_length") + 0.90 * mouth_drop) * fw)
    if _p(P, "chin_tip_length"):
        _apply_chin_tip_length(d, X, Y, g, P["chin_tip_length"] * fw)
    if _p(P, "chin_protrusion"):
        _apply_chin_protrusion(d, X, Y, g, P["chin_protrusion"] * fw)
    if _p(P, "chin_width"):
        _apply_chin_width(d, X, Y, g, P["chin_width"])
    if _p(P, "gonial_angle"):
        _apply_gonial_angle(d, X, Y, g, P["gonial_angle"])
    if _p(P, "flat_jawline"):
        _apply_flat_jawline(d, X, Y, g, P["flat_jawline"])
    # v8.4m3 male-only axes (absent from female P -> no-op)
    if _p(P, "jaw_rounding"):
        _apply_jaw_rounding(d, X, Y, g, P["jaw_rounding"])
    if _p(P, "jowl_sag"):
        _apply_jowl_sag(d, X, Y, g, P["jowl_sag"] * fw)

    if _p(P, "cheek_puff"):
        _apply_cheek_puff(d, X, Y, g, P["cheek_puff"],
                          asym=_p(P, "cheek_puff_asym"),
                          asym_side=P.get("cheek_puff_side", "left"))

    if _p(P, "nose_bridge_width"):
        _apply_nose_bridge_width(d, X, Y, g, P["nose_bridge_width"])

    if _p(P, "upper_lip_thin"):
        _apply_upper_lip_thin(d, X, Y, g, P["upper_lip_thin"])

    if _p(P, "lower_lip_thin"):
        _apply_lower_lip_thin(d, X, Y, g, P["lower_lip_thin"])
    if _p(P, "mouth_corner_droop"):
        _apply_mouth_corner_droop(d, X, Y, g, P["mouth_corner_droop"] * fw)
    if _p(P, "mouth_corner_asym"):
        _apply_mouth_corner_asym(d, X, Y, g, P["mouth_corner_asym"] * fw,
                                 P.get("mouth_asym_side", "left"))
    if _p(P, "mouth_tilt"):
        _apply_mouth_tilt(d, X, Y, g, P["mouth_tilt"] * fw)
    if _p(P, "mouth_shift"):
        sgn = -1.0 if P.get("mouth_shift_side", "left") == "right" else 1.0
        _apply_mouth_shift(d, X, Y, g, sgn * P["mouth_shift"] * fw)
    if _p(P, "upper_lip_asym"):
        _apply_upper_lip_asym(d, X, Y, g, P["upper_lip_asym"] * fw,
                              P.get("upper_lip_asym_side", "left"))
    if _p(P, "chin_shift"):
        sgn = -1.0 if P.get("chin_shift_side", "left") == "right" else 1.0
        _apply_chin_shift(d, X, Y, g, sgn * P["chin_shift"] * fw)
    if _p(P, "mouth_vertical"):
        _apply_mouth_vertical(d, X, Y, g, P["mouth_vertical"] * fw)

    if _p(P, "cheek_drop"):
        _apply_cheek_drop(d, X, Y, g, P["cheek_drop"] * fw,
                          asym=_p(P, "bilat_asym"),
                          asym_side=P.get("bilat_side", "left"))

    if _p(P, "cheekbone_pointed"):
        _apply_cheekbone_pointed(d, X, Y, g, P["cheekbone_pointed"],
                                 asym=_p(P, "bilat_asym"),
                                 asym_side=P.get("bilat_side", "left"))
    # protrusion (new) + legacy prominence name
    prot = _p(P, "cheekbone_protrusion") + _p(P, "cheekbone_prominence")
    if prot:
        _apply_cheekbone_protrusion(d, X, Y, g, prot,
                                    asym=_p(P, "bilat_asym"),
                                    asym_side=P.get("bilat_side", "left"))

    if _p(P, "lower_face_scale"):
        _apply_lower_face_scale(d, X, Y, g, P["lower_face_scale"])
    if _p(P, "face_width"):
        weak = float(P.get("width_asym_weak_mul", 1.0))
        _apply_face_width(d, X, Y, g, P["face_width"], weak_mul=weak,
                          strong_side=P.get("width_asym_side") or "left")
        fol = float(P.get("width_follow") or 0.0)
        if fol:
            # eyes/nose/mouth are centred: they follow the mean of both sides' width change
            _apply_feature_width_follow(d, X, Y, g, P["face_width"] * fol * max(0.0, 0.5 * (1.0 + weak)))
    if _p(P, "face_length"):
        _apply_face_length(d, X, Y, g, P["face_length"])
    if _p(P, "face_thirds"):
        _apply_face_thirds(d, X, Y, g, P["face_thirds"] * fw,
                           P.get("thirds_long", "mid"),
                           P.get("thirds_short", "forehead"))

    if _p(P, "double_chin"):
        _apply_double_chin(d, X, Y, g, P["double_chin"] * fw)

    if _p(P, "face_lf_warp"):
        _apply_lf_warp(d, X, Y, g, P["face_lf_warp"], P.get("lf_warp_seed", 0))

    if _p(P, "ordinary_dev"):
        _apply_ordinary_dev(d, X, Y, g, P["ordinary_dev"],
                            gender=P.get("gender") or "",
                            seed=P.get("lf_warp_seed", 0),
                            pca_mix=P.get("ordinary_pca"))

    # ----- forehead (band-limited stretch; +height = hairline up / taller forehead) -----
    if _p(P, "forehead_height") or _p(P, "forehead_width"):
        if P.get("forehead_profile"):
            _apply_forehead(d, X, Y, g, _p(P, "forehead_height") * fw,
                            _p(P, "forehead_width"), fh_factor, profile=P["forehead_profile"])
        else:
            _apply_forehead(d, X, Y, g, _p(P, "forehead_height") * fw,
                            _p(P, "forehead_width"), fh_factor)
    if _p(P, "hairline_recede"):
        _apply_hairline_recede(d, X, Y, g, P["hairline_recede"] * fw, fh_factor)

    if P.get("morph_deltas"):
        _apply_region_morph(d, X, Y, g, P["morph_deltas"])

    if P.get("force_ala_widen") or (P.get("force_sign") or {}).get("nostril_width") == "pos":
        _enforce_alae_non_narrowing(d, X, Y, g, size)
    return d.astype(np.float32)


def _apply_eye_tilt(d, X, Y, g, side, drop_px):
    """Drop the outer canthus by drop_px, slightly raise the inner canthus (negative canthal tilt)."""
    L, fw = g["L"], g["fw"]
    if side == "right":
        inner, outer = L[IDX["R_EYE_IN"]], L[IDX["R_EYE_OUT"]]
        ids = GROUPS["right_eye"] + GROUPS["right_iris"]
        brow_tail = [(46, 0.40), (53, 0.25), (52, 0.12)]
    else:
        inner, outer = L[IDX["L_EYE_IN"]], L[IDX["L_EYE_OUT"]]
        ids = GROUPS["left_eye"] + GROUPS["left_iris"]
        brow_tail = [(276, 0.40), (283, 0.25), (282, 0.12)]
    span = outer - inner
    span2 = float(np.dot(span, span)) + 1e-8
    pts, vecs = [], []
    for i in ids:
        t = float(np.dot(L[i] - inner, span) / span2)          # 0 at inner, 1 at outer
        dy = drop_px * (t - 0.12)
        dx = 0.15 * drop_px * (t - 0.12) * (1.0 if side == "right" else -1.0)  # slight inward at outer
        pts.append(L[i]); vecs.append([dx, dy])
    for i, w in brow_tail:
        pts.append(L[i]); vecs.append([0.0, drop_px * w])
    # anchors: the other eye, glabella, nose root
    other = "left" if side == "right" else "right"
    for i in GROUPS[f"{other}_eye"][:4] + [IDX["GLABELLA"], 6, 168]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    ew = g["eye_w"][side]
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.58 * ew, w0=0.16)


def _apply_brow_eye_gap(d, X, Y, g, gap_px):
    """Move both brows vertically (gap_px > 0 = up, larger brow–eye distance). Eyes stay put."""
    L = g["L"]
    pts, vecs = [], []
    for i in GROUPS["right_brow"] + GROUPS["left_brow"]:
        pts.append(L[i]); vecs.append([0.0, -gap_px])
    for i in GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["GLABELLA"], 33, 263, 133, 362]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * g["fw"], w0=0.2)


def _apply_nose_deviate(d, X, Y, g, amp_px, side):
    """Visible lateral deviation of the bridge and tip: C-curve plus a lean.

    Mid-bridge bends more than the root (C belly). The tip continues to the
    same side so the axis also tilts. Eyes and mouth stay put.
    """
    L, fw = g["L"], g["fw"]
    sgn = -1.0 if side == "right" else 1.0          # subject's right = image left = -x
    # C-curve: root almost fixed, mid-bridge strongest, tip still clearly offset
    wts = {168: -0.04, 6: 0.18, 197: 0.85, 195: 1.15, 5: 1.05, 4: 1.10, 1: 1.20}
    pts, vecs = [], []
    for i, w in wts.items():
        pts.append(L[i]); vecs.append([sgn * amp_px * w, 0.10 * amp_px * max(w, 0.0)])
    toward = GROUPS["right_ala"] if side == "right" else GROUPS["left_ala"]
    other = GROUPS["left_ala"] if side == "right" else GROUPS["right_ala"]
    for i in toward:
        pts.append(L[i]); vecs.append([sgn * amp_px * 0.70, 0.10 * amp_px])
    for i in other:
        pts.append(L[i]); vecs.append([sgn * amp_px * 0.22, 0.0])
    for i in [IDX["GLABELLA"], 9, 8, IDX["LIP_UP"], IDX["SUBNASALE"],
              IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["MOUTH_R"], IDX["MOUTH_L"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.16)


def _apply_nose_axis_tilt(d, X, Y, g, amp_px, side):
    """Rotate the nose about the root / nasion so the tip-root axis tilts."""
    L, fw = g["L"], g["fw"]
    sgn = -1.0 if side == "right" else 1.0
    root = L[168] if 168 < len(L) else L[IDX["GLABELLA"]]
    pts, vecs = [], []
    # lateral offset grows with distance below the root (rigid-ish tilt)
    for i in (168, 6, 197, 195, 5, 4, 1) + tuple(GROUPS.get("right_ala", ())) + tuple(GROUPS.get("left_ala", ())):
        dy = max(float(L[i, 1] - root[1]), 0.0)
        t = dy / max(0.28 * fw, 1.0)
        pts.append(L[i]); vecs.append([sgn * amp_px * t, 0.04 * amp_px * t])
    pts.append(L[IDX["SUBNASALE"]]); vecs.append([sgn * amp_px * 0.55, 0.0])
    for i in [IDX["GLABELLA"], 9, IDX["LIP_UP"], IDX["R_EYE_IN"], IDX["L_EYE_IN"],
              IDX["MOUTH_R"], IDX["MOUTH_L"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.18)


def _apply_nose_ala_asym(d, X, Y, g, amt, side):
    """One ala slightly bigger and a little higher; the other ala stays put."""
    L, fw = g["L"], g["fw"]
    ids = GROUPS["right_ala"] if side == "right" else GROUPS["left_ala"]
    other = GROUPS["left_ala"] if side == "right" else GROUPS["right_ala"]
    c = L[list(ids)].mean(axis=0)
    out = -1.0 if side == "right" else 1.0
    _scale_about(d, X, Y, c, amt, 0.30 * amt, 0.22 * fw, 0.18 * fw)
    _translate(d, X, Y, c, (out * 0.15 * amt * fw, -0.40 * amt * fw), 0.20 * fw, 0.16 * fw)
    # lock the other ala, tip, and eyes
    pts, vecs = [], []
    for i in list(other) + [IDX["NOSE_TIP"], IDX["SUBNASALE"], IDX["GLABELLA"],
                            IDX["R_EYE_IN"], IDX["L_EYE_IN"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    if pts:
        _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.16)


def _apply_brow_height_asym(d, X, Y, g, dy_px, side):
    """Raise or lower one brow; the other brow and both eyes stay put."""
    L, fw = g["L"], g["fw"]
    ids = GROUPS["right_brow"] if side == "right" else GROUPS["left_brow"]
    other = GROUPS["left_brow"] if side == "right" else GROUPS["right_brow"]
    pts, vecs = [], []
    for i in ids:
        pts.append(L[i]); vecs.append([0.0, dy_px])
    for i in list(other) + GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["GLABELLA"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.18)


def _apply_mouth_corner_asym(d, X, Y, g, drop_px, side):
    """Drop only one mouth corner (the other stays). Mid-lips follow a little."""
    L, fw = g["L"], g["fw"]
    if side == "right":
        pairs = ((IDX["MOUTH_R"], 1.0), (61, 1.0), (185, 0.70), (146, 0.55))
    else:
        pairs = ((IDX["MOUTH_L"], 1.0), (291, 1.0), (409, 0.70), (375, 0.55))
    pts, vecs = [], []
    for i, w in pairs:
        pts.append(L[i]); vecs.append([0.0, drop_px * w])
    for i, w in ((IDX["LIP_UP"], 0.12), (IDX["LIP_LOW"], 0.16), (13, 0.10), (14, 0.10)):
        pts.append(L[i]); vecs.append([0.0, drop_px * w])
    other = IDX["MOUTH_L"] if side == "right" else IDX["MOUTH_R"]
    for i in [other, IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["CHIN"],
              IDX["R_EYE_IN"], IDX["L_EYE_IN"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.18)


def _apply_chin_shift(d, X, Y, g, dx_px):
    """Mild lateral shift of the chin and nearby jaw, leaving ears and eyes put."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i, w in ((IDX["CHIN"], 1.00), (152, 1.00), (176, 0.75), (148, 0.90),
                 (377, 0.90), (400, 0.75), (175, 0.55), (199, 0.45),
                 (171, 0.35), (396, 0.35), (58, 0.22), (288, 0.22)):
        pts.append(L[i]); vecs.append([dx_px * w, 0.0])
    for i in GROUPS["lower_lip"]:
        pts.append(L[i]); vecs.append([0.22 * dx_px, 0.0])
    for i in [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["R_EAR"], IDX["L_EAR"],
              IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["GLABELLA"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.11 * fw, w0=0.16)


def _apply_midface(d, X, Y, g, delta_px):
    """Lengthen midface: 0 at the eye line, `delta_px` down at the mouth, decaying toward the chin."""
    eye_y, mouth_y, cx, fw = g["eye_line"], g["mouth_c"][1], g["cx"], g["fw"]
    span = max(mouth_y - eye_y, 0.08 * fw)
    t = (Y - eye_y) / span
    # smoothstep 0→1 from eyes to mouth; gaussian decay below the mouth (chin follows ~half)
    above = t <= 0
    mid = (t > 0) & (t <= 1)
    below = t > 1
    w_vert = np.zeros_like(t)
    tt = np.clip(t, 0, 1)
    w_vert[mid] = tt[mid] ** 2 * (3 - 2 * tt[mid])
    w_vert[below] = np.exp(-0.5 * ((t[below] - 1.0) / 0.65) ** 2)
    w_vert[above] = 0.0
    w_horz = np.exp(-0.5 * ((X - cx) / (0.42 * fw)) ** 2)
    d[..., 1] += w_vert * w_horz * delta_px


def _apply_philtrum(d, X, Y, g, delta_px):
    """Lengthen the philtrum: upper lip / mouth move down, nose and subnasale stay."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    # upper lip (incl. corners) fully down; lower lip follows so the lips don't just get taller
    for i in GROUPS["upper_lip"]:
        pts.append(L[i]); vecs.append([0.0, delta_px])
    for i in set(GROUPS["lower_lip"]) - set(GROUPS["upper_lip"]):
        pts.append(L[i]); vecs.append([0.0, 0.90 * delta_px])
    # anchors: nose, alae, subnasale, eyes
    for i in ([IDX["SUBNASALE"], IDX["NOSE_TIP"], 4, 5] + GROUPS["right_ala"] + GROUPS["left_ala"]
              + [IDX["R_EYE_IN"], IDX["L_EYE_IN"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.18)



def _apply_chin_lengthen(d, X, Y, g, amt_px):
    """Push the chin tip and under-chin points down; mouth/nose stay put so chin_len grows."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i, w in ((IDX["CHIN"], 1.00), (152, 1.00), (176, 0.72), (148, 0.88),
                 (377, 0.88), (400, 0.72), (175, 0.50), (199, 0.40),
                 (171, 0.30), (396, 0.30)):
        pts.append(L[i]); vecs.append([0.0, amt_px * w])
    for i in (list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
              + [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["R_EAR"], IDX["L_EAR"],
                 IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["GLABELLA"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.11 * fw, w0=0.16)


def _apply_chin_tip_length(d, X, Y, g, amt_px):
    """Lengthen ONLY the chin tip, leaving gonion / jaw width and the mouth put.

    Tighter than chin_length: the sides of the jaw barely move, so this reads
    as a long chin tip rather than a bigger lower face.
    """
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i, w in ((IDX["CHIN"], 1.00), (152, 1.00), (175, 0.55), (199, 0.40),
                 (176, 0.35), (400, 0.35), (148, 0.22), (377, 0.22)):
        pts.append(L[i]); vecs.append([0.0, amt_px * w])
    for i in (list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
              + [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["R_EAR"], IDX["L_EAR"],
                 IDX["MOUTH_R"], IDX["MOUTH_L"], 58, 288, 132, 361,
                 IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["GLABELLA"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.16)


def _apply_chin_protrusion(d, X, Y, g, amt_px):
    """Prognathic / jutting chin (주걱턱), frontal 2D proxy.

    Chin tip moves down and the chin pad gets slightly fuller/wider; the
    mentolabial fold (between lower lip and chin) drops so the pad sits more
    prominently below the lip. Mouth, nose and gonion stay put.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pts, vecs = [], []
    # tip down (and a little "forward" as downward + slight flare)
    for i, wd, wo in ((IDX["CHIN"], 1.00, 0.15), (152, 1.00, 0.15),
                      (175, 0.70, 0.20), (199, 0.55, 0.12),
                      (176, 0.45, 0.35), (400, 0.45, 0.35),
                      (148, 0.30, 0.22), (377, 0.30, 0.22)):
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i]); vecs.append([out * amt_px * wo, amt_px * wd])
    # lower lip barely follows; upper lip / nose / mouth corners / gonion locked
    for i in GROUPS["lower_lip"]:
        pts.append(L[i]); vecs.append([0.0, 0.08 * amt_px])
    for i in (list(GROUPS["upper_lip"]) + [IDX["SUBNASALE"], IDX["NOSE_TIP"],
              IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["R_EAR"], IDX["L_EAR"],
              58, 288, IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["GLABELLA"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.16)


def _apply_forehead(d, X, Y, g, height_px, width_amt, fh_factor=0.5, profile="band"):
    """Taller (+height_px) or shorter forehead, and optional forehead widening.

    +height_px moves the hairline UP (negative y) and stretches the brow-to-
    hairline band. Oval-top landmarks move with it so the measured forehead
    height actually changes. Displacement decays quickly above the hairline
    so the warp does not smear hair/background. Brows and eyes stay put.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    brow_y = 0.5 * (L[GROUPS["right_brow"], 1].mean() + L[GROUPS["left_brow"], 1].mean())
    H = forehead_points(L, fh_factor)
    hair_y = float(np.median(H[:, 1]))
    span = max(brow_y - hair_y, 0.08 * fw)   # brow is below hair (larger y)
    # vertical weight: 0 at brows, 1 at hairline, fast decay above hairline
    t = (brow_y - Y) / span
    w_vert = np.zeros_like(t)
    mid = (t >= 0) & (t <= 1.0)
    tt = np.clip(t, 0, 1)
    w_vert[mid] = tt[mid] ** 2 * (3 - 2 * tt[mid])
    above = t > 1.0
    # decay over ~0.05 fw above the hairline (moves with the hairline, then stops).
    # Tighter than 0.07 so a stronger forehead-height axis does not smear hair/background.
    w_vert[above] = np.exp(-0.5 * ((t[above] - 1.0) * span / max(0.05 * fw, 1.0)) ** 2)
    # Horizontal support is almost flat across the forehead and decays only
    # outside the face outline, so width is a smooth broad scale, not a
    # temple-corner spike (the "devil horn" artifact of the previous kernel).
    half = max(0.50 * fw, 1.0)
    r = np.abs(X - cx) / half
    w_horz = np.ones_like(r, dtype=np.float64)
    outer = r > 0.90
    w_horz[outer] = np.exp(-0.5 * ((r[outer] - 0.90) / 0.28) ** 2)
    w = w_vert * w_horz
    if height_px and profile == "shift":
        # v8.4m3 (male): above the hairline the displacement stays at full height for
        # FOREHEAD_SHIFT_PLATEAU fw and only then decays, so the hair mass slides up (and out of
        # the crop at the top) instead of being squeezed into a 0.05 fw band. The forehead skin
        # band (brow -> hairline) is the only stretched region; Jacobian stays >= 1 there.
        w_sh = np.zeros_like(t)
        w_sh[mid] = w_vert[mid]
        tp = (t[above] - 1.0) * span - FOREHEAD_SHIFT_PLATEAU * fw
        w_sh[above] = np.where(tp <= 0.0, 1.0,
                               np.exp(-0.5 * (np.maximum(tp, 0.0) / max(FOREHEAD_SHIFT_DECAY * fw, 1.0)) ** 2))
        d[..., 1] += (w_sh * w_horz) * (-height_px)
    elif height_px:
        # +height = hairline up = negative y
        d[..., 1] += w * (-height_px)
    if width_amt:
        # Horizontal scale in the brow-to-hairline band: dx ∝ (X - cx).
        # No extra lateral gain at the corners, and no landmark corner push.
        # Gain 1.8 keeps a visible but fold-safe broad widening.
        gain = 1.8
        d[..., 0] += w * (X - cx) * width_amt * gain


FOREHEAD_SHIFT_PLATEAU = 0.22   # fw above the (extrapolated) hairline that moves rigidly with it
FOREHEAD_SHIFT_DECAY = 0.30     # fw gaussian decay after the plateau (usually outside the 512 crop)


def _apply_hairline_recede(d, X, Y, g, amt_px, fh_factor=0.5):
    """v8.4m3 (male): M-shaped temple recession.

    The hairline corners above the lateral forehead (between oval points 54/103 and 284/332)
    move UP by amt_px; the central hairline stays, so the hairline reads as an M. Same
    vertical profile as the forehead "shift" mode: 0 at the brow tails, smoothstep to 1 at the
    (extrapolated) hairline, rigid for FOREHEAD_SHIFT_PLATEAU fw above it, then decay. The hair
    above the temples slides up (pure shear against the central hair), nothing is squeezed.
    Skin texture is stretched; hair density / visible scalp cannot be created by a warp.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    H = forehead_points(L, fh_factor)
    order = np.argsort(H[:, 0])
    hx, hy = H[order, 0], H[order, 1]
    for a, b, tail in ((54, 103, IDX["R_BROW_TAIL"]), (284, 332, IDX["L_BROW_TAIL"])):
        xt = 0.5 * (L[a, 0] + L[b, 0])
        hair_y = float(np.interp(xt, hx, hy))
        brow_y = float(0.5 * (L[tail, 1] + 0.5 * (L[GROUPS["right_brow"], 1].mean()
                                                  + L[GROUPS["left_brow"], 1].mean())))
        span = max(brow_y - hair_y, 0.08 * fw)
        t = (brow_y - Y) / span
        w_v = np.zeros_like(t)
        m = (t >= 0) & (t <= 1.0)
        tt = np.clip(t, 0, 1)
        w_v[m] = tt[m] ** 2 * (3 - 2 * tt[m])
        ab = t > 1.0
        tp = (t[ab] - 1.0) * span - FOREHEAD_SHIFT_PLATEAU * fw
        w_v[ab] = np.where(tp <= 0.0, 1.0,
                           np.exp(-0.5 * (np.maximum(tp, 0.0) / max(FOREHEAD_SHIFT_DECAY * fw, 1.0)) ** 2))
        w_h = np.exp(-0.5 * ((X - xt) / max(0.09 * fw, 1.0)) ** 2)
        d[..., 1] += (w_v * w_h) * (-amt_px)


def _jaw_round_targets(g):
    """Per-point targets on a U-shaped elliptic arc (v8.4m3 jaw_rounding).

    Ellipse centre (x between 132/361, y at their mean), half-width = |x_132 - xc| (per side),
    half-height = chin tip below that line. Each jaw point below the centre line is projected
    radially onto the arc. Square/hexagon corners (outside) move in, flat or V segments
    (inside) move out; 132/361 and the chin tip stay on the arc. Returns (ids, targets).
    """
    L, fw = g["L"], max(float(g["fw"]), 1e-6)
    xc = 0.5 * (L[132, 0] + L[361, 0])
    y0 = 0.5 * (L[132, 1] + L[361, 1])
    b = max(float(L[IDX["CHIN"], 1] - y0), 0.20 * fw)
    a_r = max(abs(float(L[132, 0] - xc)), 0.20 * fw)
    a_l = max(abs(float(L[361, 0] - xc)), 0.20 * fw)
    ids, tg = [], []
    for i in (58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288):
        p = L[i]
        if p[1] <= y0 + 1e-6:
            continue
        a = a_r if p[0] < xc else a_l
        q = np.array([(p[0] - xc) / a, (p[1] - y0) / b])
        r = float(np.linalg.norm(q))
        if r < 1e-6:
            continue
        ids.append(i)
        tg.append([xc + (p[0] - xc) / r, y0 + (p[1] - y0) / r])
    return ids, np.array(tg, np.float64).reshape(-1, 2)


def _apply_jaw_rounding(d, X, Y, g, amt):
    """v8.4m3 (male): round, angle-less jaw. amt in [0, 1] = blend toward the arc.

    Distinct from flat_jawline (straight / boxy, chin retracted) and gonial_angle (moves only
    the gonion). Mouth, nose, ears and 93/132/323/361 are anchored.
    """
    L, fw = g["L"], g["fw"]
    amt = float(np.clip(amt, 0.0, JAW_ROUND_AMT_MAX))
    ids, tg = _jaw_round_targets(g)
    pts, vecs = [], []
    for i, t in zip(ids, tg):
        pts.append(L[i]); vecs.append(amt * (t - L[i]))
    for i in (list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
              + [IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["SUBNASALE"], IDX["NOSE_TIP"],
                 IDX["R_EAR"], IDX["L_EAR"], 93, 323, 132, 361]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.16)


def _apply_jowl_sag(d, X, Y, g, amt_px):
    """v8.4m3 (male): jowls / soft jaw-neck border.

    The lateral jaw body (beside and below the mouth corners) and the tissue just under it
    drop and flare a little; the chin tip and the gonion barely move. Compared with
    double_chin (centred under the chin), this blurs the jaw line at the sides.
    Shading (the jowl fold / lost jaw shadow) cannot be added by a warp.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pts, vecs = [], []
    prof = ((172, 397, 0.20, 0.45), (136, 365, 0.35, 0.85), (150, 379, 0.40, 1.00),
            (149, 378, 0.30, 0.90), (176, 400, 0.15, 0.55), (148, 377, 0.05, 0.25),
            (58, 288, 0.08, 0.18))
    for ir, il, wo, wd in prof:
        for i in (ir, il):
            out = np.sign(L[i, 0] - cx) or 1.0
            pts.append(L[i]); vecs.append([out * amt_px * wo, amt_px * wd])
            if wd >= 0.85:   # soft tissue just under the jaw body follows (jaw/neck border blurs)
                pts.append(L[i] + np.array([0.0, 0.05 * fw]))
                vecs.append([out * amt_px * 0.8 * wo, amt_px * 0.75 * wd])
    pts.append(L[IDX["CHIN"]]); vecs.append([0.0, 0.10 * amt_px])
    for side, mc in ((-1.0, IDX["MOUTH_R"]), (1.0, IDX["MOUTH_L"])):
        pts.append(L[mc] + np.array([side * 0.09 * fw, 0.05 * fw]))
        vecs.append([side * 0.10 * amt_px, 0.35 * amt_px])
    for i in (list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
              + [IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["SUBNASALE"], IDX["NOSE_TIP"],
                 IDX["R_EAR"], IDX["L_EAR"], 132, 361, 93, 323]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.16)


def _apply_face_thirds(d, X, Y, g, amt_px, long_third, short_third):
    """Shift forehead:midface:lower-face proportions. One third grows, another shrinks.

    Boundaries: hairline, brow line, subnasale, chin. Eyes stay nearly fixed.
    Total face length is approximately conserved.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    H = forehead_points(L, 0.5)
    y_hair = float(np.median(H[:, 1]))
    y_brow = 0.5 * (L[GROUPS["right_brow"], 1].mean() + L[GROUPS["left_brow"], 1].mean())
    y_sub = float(g["subnasale"][1])
    y_chin = float(L[IDX["CHIN"], 1])
    # boundary displacements (positive y = down)
    hair = brow = subn = chin = 0.0
    if long_third == "forehead":
        hair -= amt_px
    if short_third == "forehead":
        hair += amt_px
    if long_third == "mid":
        subn += amt_px
    if short_third == "mid":
        subn -= amt_px
    if long_third == "lower":
        chin += amt_px
    if short_third == "lower":
        chin -= amt_px
    ys = np.array([y_hair, y_brow, y_sub, y_chin], float)
    ds = np.array([hair, brow, subn, chin], float)
    # piecewise linear interpolation of boundary motion, then smoothstep-ish
    y = Y.ravel()
    disp = np.interp(y, ys, ds, left=ds[0], right=ds[-1]).reshape(Y.shape)
    w_horz = np.exp(-0.5 * ((X - cx) / (0.48 * fw)) ** 2)
    d[..., 1] += disp * w_horz


def _apply_mouth_tilt(d, X, Y, g, amp_px):
    """Rotate the whole lip line about the mouth center (tilted mouth)."""
    L, fw = g["L"], g["fw"]
    c = g["mouth_c"]
    pts, vecs = [], []
    ids = list(dict.fromkeys(list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
                             + [IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["LIP_UP"], IDX["LIP_LOW"]]))
    half = max(0.5 * g["mouth_w"], 0.08 * fw)
    for i in ids:
        # vertical offset proportional to x from center: a small in-plane rotation
        t = float(L[i, 0] - c[0]) / half
        pts.append(L[i]); vecs.append([-0.15 * amp_px * t, amp_px * t])
    for i in [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["CHIN"], 152,
              IDX["R_EYE_IN"], IDX["L_EYE_IN"], 58, 288]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.16)


def _apply_mouth_shift(d, X, Y, g, dx_px):
    """Shift the whole mouth laterally; nose and chin stay put."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    ids = list(dict.fromkeys(list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
                             + [IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["LIP_UP"], IDX["LIP_LOW"]]))
    for i in ids:
        pts.append(L[i]); vecs.append([dx_px, 0.0])
    for i in [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["CHIN"], 152,
              IDX["R_EYE_IN"], IDX["L_EYE_IN"], 58, 288, IDX["GLABELLA"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.16)


def _apply_upper_lip_asym(d, X, Y, g, amt_px, side):
    """Raise/drop and slightly thin or shift one half of the upper lip."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    if side == "right":
        ids = [61, 185, 40, 39, 37]
    else:
        ids = [291, 409, 270, 269, 267]
    pts, vecs = [], []
    for i, w in zip(ids, (1.00, 0.85, 0.70, 0.50, 0.30)):
        if i < len(L):
            pts.append(L[i]); vecs.append([0.0, -amt_px * w])  # up looks uneven / tilted
    # lock the other half, lower lip centre, nose, chin
    other = [291, 409, 270, 269, 267] if side == "right" else [61, 185, 40, 39, 37]
    for i in other + [IDX["LIP_UP"], IDX["LIP_LOW"], IDX["SUBNASALE"], IDX["NOSE_TIP"],
                      IDX["CHIN"], IDX["R_EYE_IN"], IDX["L_EYE_IN"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.16)


def _apply_lower_face(d, X, Y, g, jaw, chin, cheek, asym, asym_side):
    """Combined jaw-width, chin-length, cheek-width and one-sided face asymmetry."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pts, vecs = [], []
    for i in GROUPS["jawline"]:
        base = _JAW_MIRROR.get(i, i)
        wj, wc = _JAW_W.get(base, 0.0), _CHIN_W.get(i, 0.0)
        sgn = np.sign(L[i, 0] - cx)
        side = "left" if L[i, 0] >= cx else "right"
        extra = asym * fw * wj if (asym and side == asym_side) else 0.0
        pts.append(L[i])
        vecs.append([sgn * (jaw * fw * wj + extra), chin * fw * wc])
    for side, ids in (("right", GROUPS["right_cheek"]), ("left", GROUPS["left_cheek"])):
        out = -1.0 if side == "right" else 1.0
        extra = 0.85 * asym * fw if (asym and side == asym_side) else 0.0
        for i in ids:
            pts.append(L[i])
            vecs.append([out * (cheek * fw + extra), 0.0])
    # mouth corner on the asymmetric side drops; the other is an anchor
    drop = 0.70 * asym * fw
    for side, idx in (("right", IDX["MOUTH_R"]), ("left", IDX["MOUTH_L"])):
        pts.append(L[idx])
        vecs.append([0.0, drop if (asym and side == asym_side) else 0.0])
    # mid-lips follow the dropped corner a little so it doesn't tear
    if asym:
        for i in (IDX["LIP_UP"], IDX["LIP_LOW"], 14, 13):
            pts.append(L[i]); vecs.append([0.0, 0.25 * drop])
    # anchors: eyes, subnasale — keep mid-face / eyes from being pulled by the jaw kernel
    for i in [IDX["R_EYE_OUT"], IDX["L_EYE_OUT"], IDX["R_EYE_IN"], IDX["L_EYE_IN"],
              IDX["SUBNASALE"], IDX["NOSE_TIP"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.11 * fw)



# (idx_right, idx_left, w_outward, w_down) — subject's right is image-left.
# Main mass is the buccal mound and jowl, below the zygoma and above the chin tip.
_PUFF_PAIRS = [
    # mid-upper zygoma (kept low so puff sits *below* the cheekbone)
    (50, 280, 0.18, 0.05),
    (101, 330, 0.22, 0.06),
    (118, 347, 0.20, 0.05),
    (119, 348, 0.16, 0.04),
    # mid / lower buccal (the chubby-cheek bulge)
    (205, 425, 1.00, 0.28),
    (187, 411, 0.95, 0.30),
    (147, 376, 0.90, 0.32),
    (123, 352, 0.85, 0.22),
    (116, 345, 0.80, 0.18),
    (117, 346, 0.55, 0.12),
    (207, 427, 0.95, 0.35),
    (216, 436, 1.00, 0.38),
    (213, 433, 0.88, 0.30),
    (192, 416, 0.75, 0.22),
    (214, 434, 0.70, 0.20),
    (135, 364, 0.65, 0.25),
    (138, 367, 0.60, 0.22),
    (215, 435, 0.80, 0.28),
    (177, 401, 0.55, 0.18),
    (206, 426, 0.70, 0.25),
    (203, 423, 0.45, 0.15),
    (36, 266, 0.50, 0.18),
    (142, 371, 0.55, 0.20),
    (126, 355, 0.40, 0.12),
    (212, 432, 0.75, 0.30),
    (202, 422, 0.50, 0.20),
    (204, 424, 0.45, 0.18),
    (194, 418, 0.40, 0.15),
    # jowl / mid-jaw: widen the lower-face contour, leave the chin tip alone
    (172, 397, 0.85, 0.22),
    (136, 365, 0.95, 0.28),
    (150, 379, 0.80, 0.22),
    (149, 378, 0.40, 0.10),
    # gonion: outward + down rounds / softens a sharp jaw angle
    (58, 288, 0.62, 0.40),
    (132, 361, 0.30, 0.12),
    # mouth corners follow only a little (fat shouldn't stretch the mouth)
    (61, 291, 0.12, 0.08),
]
_PUFF_LID_R = (145, 153, 154, 163, 144, 7)
_PUFF_LID_L = (374, 380, 381, 390, 373, 249)


def _apply_cheek_puff(d, X, Y, g, amt, asym=0.0, asym_side="left"):
    """Puff the buccal fat and jowls: outward bulge, slight downward weight, rounder jaw.

    `amt` is a fraction of face width (positive = fatter). A small `asym` (0–0.2)
    boosts one side so the puff is not perfectly symmetric.
    Lower eyelids are lifted only very slightly (and the eye opening narrowed a
    touch) as a secondary chubby-cheek cue. Eyes, nose, lips and chin tip are
    anchored so the face does not break apart.
    """
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []

    def _mul(side):
        if not asym:
            return 1.0
        return 1.0 + asym if side == asym_side else 1.0 - 0.35 * asym

    for i_r, i_l, wo, wd in _PUFF_PAIRS:
        for side, i in (("right", i_r), ("left", i_l)):
            mul = _mul(side)
            out = -1.0 if side == "right" else 1.0
            pts.append(L[i])
            vecs.append([out * amt * fw * wo * mul, amt * fw * wd * mul])

    # very mild lower-lid lift (negative y = up)
    lid_up = 0.10 * amt * fw
    for side, ids in (("right", _PUFF_LID_R), ("left", _PUFF_LID_L)):
        mul = _mul(side)
        for i in ids:
            pts.append(L[i])
            vecs.append([0.0, -lid_up * mul])

    # anchors: upper lids / iris, brows, nose, mid-lips, chin tip, ears, forehead
    anchors = (
        list(GROUPS["right_iris"]) + list(GROUPS["left_iris"])
        + [33, 133, 246, 161, 160, 159, 158, 157, 173,   # right upper / inner eye
           263, 362, 466, 388, 387, 386, 385, 384, 398]  # left upper / inner eye
        + list(GROUPS["right_brow"]) + list(GROUPS["left_brow"])
        + list(GROUPS["nose_bridge"]) + list(GROUPS["right_ala"]) + list(GROUPS["left_ala"])
        + [IDX["NOSE_TIP"], IDX["SUBNASALE"], IDX["LIP_UP"], IDX["LIP_LOW"], 13, 14,
           IDX["CHIN"], 148, 377, IDX["R_EAR"], IDX["L_EAR"], 93, 323,
           IDX["GLABELLA"], IDX["FOREHEAD_TOP"]]
    )
    for i in anchors:
        pts.append(L[i])
        vecs.append([0.0, 0.0])

    _kernel_reg(d, X, Y, np.array(pts, dtype=np.float64), np.array(vecs, dtype=np.float64),
                0.12 * fw, w0=0.18)

    # tiny extra vertical shrink of the palpebral opening (on top of the lid lift)
    for side in ("right", "left"):
        c, ew = g["eye_c"][side], g["eye_w"][side]
        _scale_about(d, X, Y, c, 0.0, -0.12 * amt * _mul(side), 0.55 * ew, 0.50 * ew)



def _side_mul(side, asym, asym_side):
    if not asym:
        return 1.0
    return 1.0 + asym if side == asym_side else 1.0 - 0.35 * asym


def _apply_nose_bridge_width(d, X, Y, g, amt):
    """Widen and slightly flatten the nasal bridge (bulbous / low-projection mid-nose)."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    # mid-bridge points: more lateral displacement further from midline
    ids = [6, 197, 195, 5, 4, 51, 45, 281, 275, 196, 419, 3, 248]
    cx = g["cx"]
    for i in ids:
        out = np.sign(L[i, 0] - cx) or 1.0
        # slightly more at mid-bridge than at root
        w = 1.0 if i in (197, 195, 5, 196, 419) else 0.65
        pts.append(L[i])
        vecs.append([out * amt * fw * w, 0.15 * amt * fw * w])  # slight down = flatter
    for i in ([IDX["GLABELLA"], 168, 9, IDX["NOSE_TIP"], IDX["SUBNASALE"]]
              + [IDX["R_EYE_IN"], IDX["L_EYE_IN"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.18)


def _apply_upper_lip_thin(d, X, Y, g, amt):
    """Thin only the upper lip (move vermillion toward the mouth slit)."""
    L, fw = g["L"], g["fw"]
    mid_y = g["lip_mid"][1]
    pts, vecs = [], []
    for i in GROUPS["upper_lip"]:
        # move down toward the lip line; corners less than the cupid's bow
        w = 0.45 if i in (IDX["MOUTH_R"], IDX["MOUTH_L"]) else 1.0
        pts.append(L[i])
        vecs.append([0.0, amt * g["lip_h"] * w])
    for i in list(GROUPS["lower_lip"]) + [IDX["SUBNASALE"], IDX["NOSE_TIP"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.18)


def _apply_mouth_corner_droop(d, X, Y, g, drop_px):
    """Drop both mouth corners (a mild frown / hanging commissure)."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i, w in ((IDX["MOUTH_R"], 1.0), (IDX["MOUTH_L"], 1.0),
                 (185, 0.70), (409, 0.70), (146, 0.55), (375, 0.55),
                 (61, 1.0), (291, 1.0)):
        pts.append(L[i]); vecs.append([0.0, drop_px * w])
    # mid-lips follow a little so the mouth doesn't tear
    for i, w in ((IDX["LIP_UP"], 0.20), (IDX["LIP_LOW"], 0.25), (13, 0.15), (14, 0.15)):
        pts.append(L[i]); vecs.append([0.0, drop_px * w])
    for i in [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["CHIN"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.18)



def _apply_lower_lip_thin(d, X, Y, g, amt):
    """Thin only the lower lip (move vermillion up toward the mouth slit)."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i in GROUPS["lower_lip"]:
        w = 0.45 if i in (IDX["MOUTH_R"], IDX["MOUTH_L"]) else 1.0
        pts.append(L[i])
        vecs.append([0.0, -amt * g["lip_h"] * w])
    for i in list(GROUPS["upper_lip"]) + [IDX["CHIN"], IDX["SUBNASALE"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.18)


def _apply_mouth_vertical(d, X, Y, g, down_px):
    """Move the whole mouth downward (lower-set mouth). Nose stays put; chin follows a little."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    for i in list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"]):
        pts.append(L[i]); vecs.append([0.0, down_px])
    # chin follows slightly so the lower face does not tear
    pts.append(L[IDX["CHIN"]]); vecs.append([0.0, 0.22 * down_px])
    for i in [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["R_EYE_IN"], IDX["L_EYE_IN"],
              IDX["R_EYE_OUT"], IDX["L_EYE_OUT"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.18)


def _apply_brow_tilt(d, X, Y, g, drop_px):
    """Drop the outer brow tail (negative brow tilt). Inner brow and eyes stay put."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    # MediaPipe brow: inner ... mid ... tail. Tail gets the drop, mid a bit, inner none.
    tails = {
        "right": [(IDX["R_BROW_TAIL"], 1.00), (53, 0.70), (52, 0.35), (65, 0.15)],
        "left":  [(IDX["L_BROW_TAIL"], 1.00), (283, 0.70), (282, 0.35), (295, 0.15)],
    }
    for side, pairs in tails.items():
        for i, w in pairs:
            pts.append(L[i]); vecs.append([0.0, drop_px * w])
    for i in GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["GLABELLA"], 9, 107, 336]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.08 * fw, w0=0.18)


def _apply_brow_arch(d, X, Y, g, amt_px):
    """Flatten the brow arch: mid-brow moves down toward the eye (less peaked)."""
    L, fw = g["L"], g["fw"]
    pts, vecs = [], []
    # mid-brow points (approx 52/53 and 282/283 are mid-lateral; 65/295 mid)
    for i, w in ((52, 1.00), (53, 0.85), (65, 0.70), (66, 0.40),
                 (282, 1.00), (283, 0.85), (295, 0.70), (296, 0.40)):
        pts.append(L[i]); vecs.append([0.0, amt_px * w])
    # tails and inner head, and the eyes, are anchors
    for i in (IDX["R_BROW_TAIL"], IDX["L_BROW_TAIL"], 107, 336, 55, 285,
              *GROUPS["right_eye"], *GROUPS["left_eye"], IDX["GLABELLA"]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.07 * fw, w0=0.18)


def _apply_chin_width(d, X, Y, g, amt):
    """Widen (or narrow if amt<0) the chin itself, leaving gonion / cheeks mostly alone."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    chin = L[IDX["CHIN"]]
    pts, vecs = [], []
    for i, w in ((152, 0.15), (175, 0.55), (199, 0.40), (176, 0.85), (400, 0.85),
                 (148, 0.70), (377, 0.70), (149, 0.40), (378, 0.40),
                 (171, 0.50), (396, 0.50), (140, 0.35), (369, 0.35)):
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i])
        vecs.append([out * amt * fw * w, 0.08 * amt * fw * w])
    for i in [58, 288, 132, 361, IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["LIP_LOW"],
              IDX["SUBNASALE"], IDX["NOSE_TIP"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.18)


def _apply_gonial_angle(d, X, Y, g, amt):
    """Square the jaw angle: gonion moves down and slightly out (more angular)."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pts, vecs = [], []
    # 58/288 = gonion, 132/361 just above, 172/397 just below toward jaw body
    for ir, il, wo, wd in ((58, 288, 0.70, 1.00), (132, 361, 0.40, 0.45),
                           (172, 397, 0.55, 0.70), (136, 365, 0.25, 0.30)):
        for i in (ir, il):
            out = np.sign(L[i, 0] - cx) or 1.0
            pts.append(L[i])
            vecs.append([out * amt * fw * wo, amt * fw * wd])
    for i in [IDX["CHIN"], 152, 176, 400, IDX["MOUTH_R"], IDX["MOUTH_L"],
              IDX["R_EAR"], IDX["L_EAR"], IDX["SUBNASALE"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.18)


def _resolve_jaw_rounding_conflicts(P):
    """v8.4m3: jaw_rounding vs the boxy / squarer male axes (male only).

    - flat_jawline wins (Sky wants it ON): a boxy + round sum is meaningless, so jaw_rounding is
      dropped for that sample. MALE p 0.35 x (1 - 0.15) ~= 0.30 effective.
    - gonial_angle > 0 (squarer) with jaw_rounding: the sign flips to the soft/obtuse side
      (same magnitude, no reduction), so the two do not cancel.
    """
    if float(P.get("flat_jawline") or 0) > 0:
        P["jaw_rounding"] = 0.0
        P["jaw_rounding_dropped"] = "flat_jawline"
        return
    if float(P.get("gonial_angle") or 0) > 0:
        P["gonial_angle"] = round(-float(P["gonial_angle"]), 5)
        P["gonial_flipped_by_rounding"] = True


def _damp_competing_flat_jawline(P):
    """When flat_jawline is on, shrink stacked / opposing lower-face axes.

    Stacking it with a wide jaw_width or gonial_angle would over-represent
    boxy jaws and bias the model toward V-line slimming everyone. Opposing
    chin-down axes would cancel the retracted / flattened chin.
    """
    damp = {}
    if float(P.get("jaw_width") or 0) > 0:
        P["jaw_width"] = round(float(P["jaw_width"]) * 0.45, 5)
        damp["jaw_width"] = 0.45
    if float(P.get("gonial_angle") or 0) != 0:
        P["gonial_angle"] = round(float(P["gonial_angle"]) * 0.35, 5)
        damp["gonial_angle"] = 0.35
    if float(P.get("chin_width") or 0) > 0:
        P["chin_width"] = round(float(P["chin_width"]) * 0.40, 5)
        damp["chin_width"] = 0.40
    for k in ("chin_length", "chin_tip_length", "chin_protrusion"):
        if float(P.get(k) or 0) > 0:
            P[k] = round(float(P[k]) * 0.35, 5)
            damp[k] = 0.35
    if damp:
        P["flat_jawline_damp"] = damp


def _jawline_pointedness(g):
    """How pointed the GT jaw V is (chin sagitta below the gonion-gonion line / fw).

    Already-boxy jaws get a lower factor so we do not keep widening them and
    teach the model to V-line every wide jaw. A typical pointed celebrity chin
    scores ~1.0; a nearly straight jawline scores ~0.2.
    """
    L, fw = g["L"], max(float(g["fw"]), 1e-6)
    chin = L[IDX["CHIN"]]
    gL, gR = L[288], L[58]
    v = gR - gL
    n = np.array([-v[1], v[0]], dtype=np.float64)
    n = n / (np.linalg.norm(n) + 1e-8)
    if n[1] < 0:
        n = -n
    mid = 0.5 * (gL + gR)
    sag = float(np.dot(chin - mid, n)) / fw
    t = (sag - 0.055) / 0.085
    return float(np.clip(t, 0.20, 1.0)), sag


def _apply_flat_jawline(d, X, Y, g, amt):
    """Flatten a pointed V-jaw into a straighter, boxier jawline.

    On a beautiful GT: retract / blunt the chin tip (up, less pointed),
    flatten the chin bottom into a wider shelf, and push the gonial / side-jaw
    region out and slightly down so the chin-to-jaw contour is closer to a
    straight line. Inverse the model learns: sculpt the chin and narrow the
    side jaw. `amt` is a face-width fraction (same units as gonial_angle).
    Mouth, nose, eyes and ears are anchored so the neck and midface do not tear.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    vf, sag = _jawline_pointedness(g)
    amt = amt * vf
    # (index, out_weight, down_weight) — down is +y. Chin tip is UP (negative down).
    # Pairs are listed as right/left. Weights rise smoothly from chin to gonion
    # so adjacent points do not fold.
    pairs = [
        # chin tip / pad: retract up, slightly blunt (small outward on the pad)
        (IDX["CHIN"], 0.00, -0.55),
        (152, 0.00, -0.55),
        (175, 0.12, -0.28),
        (199, 0.08, -0.20),
        # chin sides: stay almost level with the raised tip, go out (flatten the V)
        (148, 0.40, -0.08),
        (377, 0.40, -0.08),
        (176, 0.52, 0.08),
        (400, 0.52, 0.08),
        # jaw body -> gonion: out + down (straightens the contour)
        (149, 0.62, 0.22),
        (378, 0.62, 0.22),
        (150, 0.74, 0.38),
        (379, 0.74, 0.38),
        (136, 0.88, 0.52),
        (365, 0.88, 0.52),
        (172, 0.98, 0.70),
        (397, 0.98, 0.70),
        (58,  1.00, 0.82),   # gonion
        (288, 1.00, 0.82),
        (132, 0.48, 0.38),   # just above gonion
        (361, 0.48, 0.38),
        (93,  0.14, 0.10),   # near ear, mild
        (323, 0.14, 0.10),
    ]
    pts, vecs = [], []
    seen = set()
    for i, wo, wd in pairs:
        if i in seen:
            continue
        seen.add(i)
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i])
        vecs.append([out * amt * fw * wo, amt * fw * wd])
    # anchors: mouth, nose, eyes, ears, glabella (neck decays via kernel+w0)
    for i in (list(GROUPS["upper_lip"]) + list(GROUPS["lower_lip"])
              + [IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["LIP_LOW"],
                 IDX["SUBNASALE"], IDX["NOSE_TIP"],
                 IDX["R_EAR"], IDX["L_EAR"],
                 IDX["R_EYE_IN"], IDX["L_EYE_IN"], IDX["GLABELLA"],
                 234, 454]):
        if i not in seen:
            pts.append(L[i]); vecs.append([0.0, 0.0]); seen.add(i)
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.16)


def apply_flatjaw_overrides(spec, prob=None, strength=None):
    """Apply --flatjaw-prob / --flatjaw-strength to a (copied) spec."""
    out = {k: dict(v) for k, v in spec.items()}
    if "flat_jawline" not in out:
        out["flat_jawline"] = dict(p=0.28, sigma=0.080, mode="pos", independent_p=True)
    if prob is not None and not out["flat_jawline"].get("gender_locked"):
        out["flat_jawline"]["p"] = float(prob)
    if strength is not None:
        out["flat_jawline"]["sigma"] = float(out["flat_jawline"].get("sigma", 0.032)) * float(strength)
    return out


def _apply_feature_width_follow(d, X, Y, g, amt):
    """Move eye / nose / mouth widths part-way with a face-width change.

    `amt` is a face-width fraction (already multiplied by width_follow, typically
    0.45–0.75 of face_width). Eyes, inter-eye distance, alae and mouth scale in
    the same direction as the face, so a wide face does not keep tiny features.
    Independent feature axes (eye_width, nostril_width, mouth_width, …) still
    stack on top and teach residual mismatch.
    """
    if not amt:
        return
    fw, L, cx = g["fw"], g["L"], g["cx"]
    for side in ("right", "left"):
        c, ew = g["eye_c"][side], g["eye_w"][side]
        out = -1.0 if side == "right" else 1.0
        # inter-eye distance follows (half on each eye)
        _translate(d, X, Y, c, (out * amt * fw / 2, 0.0), 0.8 * ew, 0.7 * ew)
        # eye width follows as a relative scale
        _scale_about(d, X, Y, c, amt, 0.0, 0.70 * ew, 0.55 * ew)
    nw = g["nose_w"]
    _scale_about(d, X, Y, g["nose_c"], amt, 0.10 * amt, 0.70 * nw, 0.45 * nw)
    if "nose_tip" in g:
        _scale_about(d, X, Y, g["nose_tip"], 0.7 * amt, 0.10 * amt, 0.38 * nw, 0.32 * nw)
    mw = g["mouth_w"]
    _scale_about(d, X, Y, g["mouth_c"], amt, 0.0, 1.0 * mw, 0.5 * mw)


def _apply_region_morph(d, X, Y, g, deltas):
    """Moderate independent proportion/angle tweaks (Western pop envelope).

    Each delta is a relative change of that trait (or degrees for angles).
    Reuses the same smooth kernels as the named axes so the field stays fold-free.
    """
    if not deltas:
        return
    fw = g["fw"]

    def rel(key):
        return float(deltas.get(key) or 0.0)

    if rel("face_w"):
        _apply_face_width(d, X, Y, g, rel("face_w"))
        # light feature follow at mid follow 0.6 so morph width also looks natural
        _apply_feature_width_follow(d, X, Y, g, rel("face_w") * 0.60)
    if rel("face_h"):
        _apply_face_length(d, X, Y, g, rel("face_h"))
    if rel("forehead_h") or rel("forehead_w"):
        _apply_forehead(d, X, Y, g, rel("forehead_h") * fw, rel("forehead_w"))
    if rel("midface"):
        _apply_midface(d, X, Y, g, rel("midface") * fw)
    if rel("philtrum"):
        _apply_philtrum(d, X, Y, g, rel("philtrum") * fw)
    if rel("chin_len"):
        _apply_chin_lengthen(d, X, Y, g, rel("chin_len") * fw)
    if rel("jaw_w"):
        # jaw_width in _apply_lower_face is a fw fraction
        _apply_lower_face(d, X, Y, g, jaw=rel("jaw_w"), chin=0.0, cheek=0.0, asym=0.0, asym_side="left")
    dist = abs(g["eye_c"]["left"][0] - g["eye_c"]["right"][0])
    if rel("eye_dist") or rel("eye_w"):
        for side in ("right", "left"):
            c, ew = g["eye_c"][side], g["eye_w"][side]
            out = -1.0 if side == "right" else 1.0
            if rel("eye_dist"):
                _translate(d, X, Y, c, (out * rel("eye_dist") * dist / 2, 0.0), 0.8 * ew, 0.7 * ew)
            if rel("eye_w"):
                _scale_about(d, X, Y, c, rel("eye_w"), 0.0, 0.70 * ew, 0.55 * ew)
    if rel("temple_gap"):
        # push zygoma / outer cheek out (or in) to change ex-to-outline gap, eyes stay
        L, cx = g["L"], g["cx"]
        pts, vecs = [], []
        for i, w in ((50, 0.85), (280, 0.85), (123, 0.55), (352, 0.55),
                     (116, 0.40), (345, 0.40), (234, 0.20), (454, 0.20)):
            out = np.sign(L[i, 0] - cx) or 1.0
            pts.append(L[i]); vecs.append([out * rel("temple_gap") * fw * w, 0.0])
        for i in (list(g.get("eye_c", {}).values()) if False else
                  [IDX["R_EYE_OUT"], IDX["L_EYE_OUT"], IDX["R_EYE_IN"], IDX["L_EYE_IN"]]):
            pts.append(L[i]); vecs.append([0.0, 0.0])
        if pts:
            _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.18)
    if rel("nose_w"):
        nw = g["nose_w"]
        _scale_about(d, X, Y, g["nose_c"], rel("nose_w"), 0.10 * rel("nose_w"), 0.70 * nw, 0.45 * nw)
    if rel("nose_len"):
        _translate(d, X, Y, g["nose_c"], (0.0, rel("nose_len") * fw), 0.55 * g["nose_w"], 0.60 * g["nose_w"])
    if rel("mouth_w"):
        mw = g["mouth_w"]
        _scale_about(d, X, Y, g["mouth_c"], rel("mouth_w"), 0.0, 1.0 * mw, 0.5 * mw)
    if rel("eye_tilt"):
        # degrees → approx fw fraction: 2.5° on a 30 mm fissure is small; 1° ≈ 0.004 fw
        drop = rel("eye_tilt") * 0.004 * fw
        for side in ("right", "left"):
            _apply_eye_tilt(d, X, Y, g, side, drop)
    if rel("gonial"):
        # 6.5° pop SD; 1° ≈ 0.003 fw of gonial move (rough)
        _apply_gonial_angle(d, X, Y, g, rel("gonial") * 0.003)


def apply_wh_overrides(spec, forehead_scale=None, width_scale=None):
    """Optional CLI multipliers on forehead / moderate width named axes."""
    out = {k: dict(v) for k, v in spec.items()}
    if forehead_scale is not None:
        for k in ("forehead_height", "forehead_width"):
            if k in out:
                out[k]["sigma"] = float(out[k].get("sigma", 0.05)) * float(forehead_scale)
    if width_scale is not None:
        for k in ("face_width", "cheek_width", "cheekbone_protrusion"):
            if k in out:
                out[k]["sigma"] = float(out[k].get("sigma", 0.03)) * float(width_scale)
    return out



def _apply_cheekbone_pointed(d, X, Y, g, amt, asym=0.0, asym_side="left"):
    """Angular / pointy zygoma: tight kernel at the apex, slightly up and out."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pairs = [
        (50, 280, 1.00, -0.35),
        (101, 330, 0.70, -0.22),
        (118, 347, 0.30, -0.08),
    ]
    pts, vecs = [], []
    for ir, il, w_out, w_up in pairs:
        for side, i in (("right", ir), ("left", il)):
            mul = _side_mul(side, asym, asym_side)
            out = -1.0 if side == "right" else 1.0
            pts.append(L[i])
            vecs.append([out * amt * fw * w_out * mul, w_up * amt * fw * mul])
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["SUBNASALE"], IDX["NOSE_TIP"],
              IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["CHIN"], 58, 288, 205, 425]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.065 * fw, w0=0.16)


def _apply_cheekbone_protrusion(d, X, Y, g, amt, asym=0.0, asym_side="left"):
    """Broader lateral zygoma protrusion (광대 돌출) — volume, not a sharp point."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pairs = [
        (50, 280, 0.90, -0.08),
        (101, 330, 1.00, -0.06),
        (118, 347, 0.85, -0.02),
        (119, 348, 0.65, 0.00),
        (117, 346, 0.45, 0.02),
        (123, 352, 0.35, 0.04),
        (116, 345, 0.22, 0.02),
    ]
    pts, vecs = [], []
    for ir, il, w_out, w_up in pairs:
        for side, i in (("right", ir), ("left", il)):
            mul = _side_mul(side, asym, asym_side)
            out = -1.0 if side == "right" else 1.0
            pts.append(L[i])
            vecs.append([out * amt * fw * w_out * mul, w_up * amt * fw * mul])
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + GROUPS["right_iris"] + GROUPS["left_iris"]
              + [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["MOUTH_R"], IDX["MOUTH_L"],
                 IDX["CHIN"], 58, 288]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.11 * fw, w0=0.16)


def _apply_face_width(d, X, Y, g, amt, weak_mul=1.0, strong_side="left"):
    """Widen (or narrow) the face about the midline — cheeks, zygoma, AND jaw.

    Ears follow a little so the outline reads wider, not just a heavier jaw.
    Eyes and the nasal midline stay put so identity holds.

    v8 asymmetry: `strong_side` ("left"/"right") gets the full `amt`; the other side gets
    `weak_mul * amt` (1 = symmetric, 0 = only one side moves, <0 = other side moves the
    opposite way). Midline is anchored; the kernel blends across, so there is no crease.
    Works in the frontalized frame under --pose3d.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pts, vecs = [], []
    # MediaPipe: subject's right is smaller x in a frontal crop (camera view).
    # "right" = subject's right cheek (x < cx).
    def _side_mul(x):
        if weak_mul == 1.0:
            return 1.0
        is_right = (x < cx)
        strong = (strong_side == "right" and is_right) or (strong_side == "left" and not is_right)
        return 1.0 if strong else float(weak_mul)
    # (index, weight) — zygoma / mid-cheek are first-class, jaw is included, ears mild
    pairs = [
        # zygoma apex and body
        (50, 1.00), (280, 1.00), (101, 0.95), (330, 0.95),
        (118, 0.80), (347, 0.80), (119, 0.70), (348, 0.70),
        (123, 0.75), (352, 0.75), (116, 0.65), (345, 0.65),
        (117, 0.55), (346, 0.55),
        # mid-cheek / buccal
        (205, 0.85), (425, 0.85), (187, 0.50), (411, 0.50),
        # jaw / gonion
        (58, 0.90), (288, 0.90), (132, 0.70), (361, 0.70),
        (172, 0.75), (397, 0.75), (136, 0.65), (365, 0.65),
        (150, 0.50), (379, 0.50), (149, 0.35), (378, 0.35),
        (176, 0.20), (400, 0.20),
        # temples / ear follow (mild, so the whole face, not just the jaw, widens)
        (234, 0.28), (454, 0.28), (93, 0.35), (323, 0.35),
        (127, 0.30), (356, 0.30),
    ]
    seen = set()
    for i, w in pairs:
        if i in seen or i >= len(L):
            continue
        seen.add(i)
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i])
        vecs.append([out * amt * fw * w * _side_mul(L[i, 0]), 0.0])
    # also pull generic cheek group points not already listed
    for i in list(GROUPS.get("right_cheek", ())) + list(GROUPS.get("left_cheek", ())):
        if i in seen:
            continue
        seen.add(i)
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i]); vecs.append([out * amt * fw * 0.55 * _side_mul(L[i, 0]), 0.0])
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + GROUPS["right_iris"] + GROUPS["left_iris"]
              + [IDX["NOSE_TIP"], IDX["SUBNASALE"], IDX["GLABELLA"],
                 IDX["R_EYE_IN"], IDX["L_EYE_IN"], 1, 4, 5]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.12 * fw, w0=0.16)


def _apply_face_length(d, X, Y, g, amt):
    """Lengthen the face: chin down, hairline slightly up, midface stretches a little."""
    L, fw = g["L"], g["fw"]
    mid = g["eye_line"]
    pts, vecs = [], []
    for i in GROUPS["jawline"] + GROUPS.get("chin", [IDX["CHIN"]]):
        t = np.clip((L[i, 1] - mid) / max(0.28 * fw, 1.0), 0.0, 1.4)
        pts.append(L[i]); vecs.append([0.0, amt * fw * t])
    # hairline / forehead top up a little (negative y)
    try:
        from .landmarks import forehead_points
        for p in forehead_points(L, 0.5):
            pts.append(p); vecs.append([0.0, -0.55 * amt * fw])
    except Exception:
        pts.append(L[IDX["FOREHEAD_TOP"]]); vecs.append([0.0, -0.55 * amt * fw])
    for i in GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["NOSE_TIP"], IDX["GLABELLA"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.14 * fw, w0=0.16)


def _apply_cheekbone_prominence(d, X, Y, g, amt, asym=0.0, asym_side="left"):
    """Lateral, angular zygoma protrusion (광대 뾰족/돌출).

    `amt` is a fraction of face width. Positive = more prominent / more lateral
    and slightly upward (angular cheekbone), without dropping the mid-cheek like
    cheek_drop or puffing the buccal fat like cheek_puff.
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pairs = [
        # apex of the zygomatic arch — strongest, most angular
        (50, 280, 1.00, -0.22),
        (101, 330, 0.90, -0.18),
        (118, 347, 0.70, -0.12),
        (119, 348, 0.45, -0.06),
        (117, 346, 0.28, -0.02),
        # a little width at the outer mid-cheek so it doesn't look like a spike
        (123, 352, 0.18, 0.00),
    ]
    pts, vecs = [], []
    for ir, il, w_out, w_up in pairs:
        for side, i in (("right", ir), ("left", il)):
            mul = _side_mul(side, asym, asym_side)
            out = -1.0 if side == "right" else 1.0
            pts.append(L[i])
            vecs.append([out * amt * fw * w_out * mul, w_up * amt * fw * mul])
    # keep eyes, nose, lips, jaw angle from being dragged
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + GROUPS["right_iris"] + GROUPS["left_iris"]
              + [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["MOUTH_R"], IDX["MOUTH_L"],
                 IDX["CHIN"], 58, 288]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.09 * fw, w0=0.16)


def _apply_cheek_drop(d, X, Y, g, drop_px, asym=0.0, asym_side="left"):
    """Lower the zygomatic / mid-cheek mound (low cheekbones). Eyes stay put."""
    L, fw = g["L"], g["fw"]
    # (idx_r, idx_l, weight) — higher on the zygoma, lower on buccal
    pairs = [
        (50, 280, 1.00), (101, 330, 0.95), (118, 347, 0.85), (119, 348, 0.70),
        (117, 346, 0.55), (123, 352, 0.40), (116, 345, 0.30),
        (205, 425, 0.20), (187, 411, 0.15),
    ]
    pts, vecs = [], []
    for ir, il, w in pairs:
        for side, i in (("right", ir), ("left", il)):
            mul = _side_mul(side, asym, asym_side)
            pts.append(L[i]); vecs.append([0.0, drop_px * w * mul])
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + GROUPS["right_iris"] + GROUPS["left_iris"]
              + [IDX["SUBNASALE"], IDX["NOSE_TIP"], IDX["MOUTH_R"], IDX["MOUTH_L"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.11 * fw, w0=0.18)


def _apply_lower_face_scale(d, X, Y, g, amt):
    """Enlarge the lower face relative to the upper: jaw/chin move down and slightly out.

    amt is a fraction of face width (0.03 ≈ modest heavy-lower-face look).
    """
    L, fw, cx = g["L"], g["fw"], g["cx"]
    pivot_y = g["subnasale"][1] if "subnasale" in g else g["nose_c"][1]
    pts, vecs = [], []
    # jawline + chin + mouth move down, more toward the chin; slight outward
    for i in GROUPS["jawline"] + GROUPS["chin"] + GROUPS["lower_lip"] + GROUPS["upper_lip"]:
        t = np.clip((L[i, 1] - pivot_y) / max(0.22 * fw, 1.0), 0.0, 1.5)
        out = np.sign(L[i, 0] - cx)
        pts.append(L[i])
        vecs.append([out * amt * fw * 0.45 * t, amt * fw * t])
    for i in (GROUPS["right_eye"] + GROUPS["left_eye"] + [IDX["GLABELLA"], IDX["NOSE_TIP"],
              IDX["SUBNASALE"], IDX["R_EAR"], IDX["L_EAR"]]):
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.13 * fw, w0=0.16)


def _apply_double_chin(d, X, Y, g, amt_px):
    """Submental bulge (double-chin / short-neck). Chin tip barely moves so the
    under-chin tissue can drop and widen independently — that's what reads as a
    double chin, including a heavier / obesity-level tail."""
    L, fw, cx = g["L"], g["fw"], g["cx"]
    chin = L[IDX["CHIN"]]
    below = chin + np.array([0.0, 0.18 * fw])
    lower = chin + np.array([0.0, 0.28 * fw])
    pts, vecs = [], []
    # chin tip almost stays; under-jaw points drop and flare
    for i, wo, wd in ((152, 0.05, 0.12),          # chin tip: slight follow only
                      (148, 0.28, 0.85), (377, 0.28, 0.85),
                      (176, 0.50, 1.10), (400, 0.50, 1.10),
                      (149, 0.55, 0.80), (378, 0.55, 0.80),
                      (150, 0.35, 0.45), (379, 0.35, 0.45),
                      (172, 0.30, 0.35), (397, 0.30, 0.35)):
        out = np.sign(L[i, 0] - cx) or 1.0
        pts.append(L[i])
        vecs.append([out * amt_px * wo, amt_px * wd])
    # virtual submental + neck control points (bulge + width)
    for dx, dy, wo, wd in (
        (-0.10, 0.00, 0.85, 1.25), (0.00, 0.00, 0.15, 1.45), (0.10, 0.00, 0.85, 1.25),
        (-0.18, 0.02, 0.70, 0.95), (0.18, 0.02, 0.70, 0.95),
        (-0.12, 0.10, 0.60, 1.10), (0.00, 0.12, 0.10, 1.20), (0.12, 0.10, 0.60, 1.10),
    ):
        pts.append(chin + np.array([dx * fw, (0.16 + dy) * fw]))
        vecs.append([np.sign(dx) * amt_px * wo if dx else 0.0, amt_px * wd])
    # anchors: mouth, nose, ears, gonion so the bulge stays under the jaw
    for i in [IDX["LIP_LOW"], IDX["MOUTH_R"], IDX["MOUTH_L"], IDX["SUBNASALE"],
              IDX["NOSE_TIP"], IDX["R_EAR"], IDX["L_EAR"], 58, 288, 13, 14]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.14 * fw, w0=0.16)


def _apply_lf_warp(d, X, Y, g, amt, seed=0):
    """Small smooth random warp inside the face (diversity; not a beauty-direction flip)."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    fw, cx = g["fw"], g["cx"]
    cy = g["eye_line"] + 0.18 * fw
    n = int(rng.integers(5, 8))
    for _ in range(n):
        ang = float(rng.uniform(0, 2 * np.pi))
        rad = float(rng.uniform(0.06, 0.40)) * fw
        c = np.array([cx + rad * np.cos(ang) * 0.85,
                      cy + rad * np.sin(ang) * 1.05])
        vec = rng.normal(size=2)
        nrm = float(np.linalg.norm(vec)) + 1e-8
        vec = vec / nrm * amt * fw * float(rng.uniform(0.35, 1.0))
        sx = float(rng.uniform(0.12, 0.22)) * fw
        sy = float(rng.uniform(0.12, 0.22)) * fw
        _translate(d, X, Y, c, vec, sx, sy)
    # taper outside the face so the background barely moves
    w = np.exp(-0.5 * (((X - cx) / (0.55 * fw)) ** 2 + ((Y - cy) / (0.62 * fw)) ** 2))
    # re-weight only the increment is hard (we added in place). Apply a soft
    # reduction outside by blending toward 0 with (1-w) * 0.7... skip; kernel
    # Gaussians already decay. The face-window is implicit in blob placement.


# Default co-occurrence weights for a "typical ordinary vs celebrity" shift.
# Values are in the same units as each named type (fractions of fw or relative
# scale). Signs follow the one-sided UGLY direction of DEFAULT_SPEC.
# These are a hand-designed prior; replace with estimate_ordinary_dev.py output
# (Attractive=1 vs Attractive=-1 landmark means) when that data is available.
ORDINARY_COEFFS = {
    "all": {
        "eye_size": -0.055, "eye_opening": -0.045, "eye_distance": 0.016, "eye_tilt": 0.014,
        "philtrum_length": 0.014, "midface_length": 0.016,
        "nostril_width": 0.070, "nose_length": 0.016, "nose_tip_width": 0.090, "nose_bridge_width": 0.050,
        "mouth_width": -0.055, "lips_thin": 0.090, "upper_lip_thin": 0.090, "mouth_corner_droop": 0.012,
        "cheek_puff": 0.022, "cheek_drop": 0.016, "cheekbone_prominence": 0.018,
        "lower_face_scale": 0.016, "double_chin": 0.016,
        "forehead_height": -0.018, "jaw_width": 0.024, "chin_length": 0.016, "brow_eye_gap": -0.010,
    },
    "female": {
        "jaw_width": 0.028, "chin_length": 0.020, "brow_eye_gap": -0.014,
    },
    "male": {
        "jaw_width": -0.024, "chin_length": -0.020, "brow_eye_gap": 0.010,
    },
}

_ORDINARY_PRIOR = None  # cached landmark-mean prior, loaded lazily


def load_ordinary_prior(path=None):
    """Load an estimated landmark-mean / PCA prior written by estimate_ordinary_dev.py.

    Expected JSON: {gender: {"mean_dxy": [[dx,dy], ... 478], "pca": [{"scale": s, "dxy": ...}, ...]}}
    Coordinates are in a 512 aligned crop (same convention as the generator).
    """
    global _ORDINARY_PRIOR
    if path is None:
        path = Path(__file__).with_name("ordinary_dev_prior.json")
    path = Path(path)
    if not path.is_file():
        _ORDINARY_PRIOR = False
        return None
    import json
    with open(path, encoding="utf-8") as f:
        _ORDINARY_PRIOR = json.load(f)
    return _ORDINARY_PRIOR


def _apply_ordinary_dev(d, X, Y, g, amt, gender="", seed=0, pca_mix=None):
    """Correlated bundle of ordinary-face deviations from a 'celebrity mean'.

    Why this exists: independently sampled distortions don't look like real
    non-celebrity faces, so a model trained on them under-recognises ordinary
    unattractive faces as 'already distorted'. This type applies several
    uglier-direction changes *together* (eyes smaller + philtrum longer +
    heavier lower face + …), with mild random scale noise, optionally along
    estimated (unattractive − attractive) landmark PCA modes.
    """
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    gender = (gender or "all").lower()
    if gender not in ("male", "female"):
        gender = "all"

    # --- optional data-driven landmark path ---
    if _ORDINARY_PRIOR is None:
        load_ordinary_prior()
    prior = _ORDINARY_PRIOR if _ORDINARY_PRIOR else None
    used_landmarks = False
    if isinstance(prior, dict):
        rec = prior.get(gender) or prior.get("all") or prior.get("female")
        if rec and rec.get("mean_dxy"):
            used_landmarks = True
            _apply_ordinary_from_prior(d, X, Y, g, amt, rec, pca_mix, rng)

    # --- always also apply the named correlated bundle (hand prior, or as a
    # residual on top of a weak landmark prior). If a landmark prior was used,
    # scale the bundle down so we don't double-count. ---
    bundle_scale = 0.35 if used_landmarks else 1.0
    coeffs = dict(ORDINARY_COEFFS["all"])
    coeffs.update(ORDINARY_COEFFS.get(gender, {}))
    for k in list(coeffs):
        noise = 1.0 + 0.22 * float(np.clip(rng.normal(), -2, 2))
        coeffs[k] = coeffs[k] * amt * bundle_scale * noise

    fw = g["fw"]
    # eyes (size / opening / distance / tilt) — reuse the same primitives
    for side in ("right", "left"):
        c, ew = g["eye_c"][side], g["eye_w"][side]
        out = -1.0 if side == "right" else 1.0
        if coeffs.get("eye_distance"):
            _translate(d, X, Y, c, (out * coeffs["eye_distance"] * fw / 2, 0.0), 0.8 * ew, 0.7 * ew)
        sc = coeffs.get("eye_size") or 0.0
        if sc:
            _scale_about(d, X, Y, c, 0.6 * sc, sc, 0.7 * ew, 0.7 * ew)
        op = coeffs.get("eye_opening") or 0.0
        if op:
            _scale_about(d, X, Y, c, 0.15 * op, op, 0.65 * ew, 0.55 * ew)
    if coeffs.get("eye_tilt"):
        for side in ("right", "left"):
            _apply_eye_tilt(d, X, Y, g, side, coeffs["eye_tilt"] * fw)
    if coeffs.get("brow_eye_gap"):
        _apply_brow_eye_gap(d, X, Y, g, coeffs["brow_eye_gap"] * fw)
    if coeffs.get("nostril_width"):
        nw = g["nose_w"]
        nw_amt = abs(float(coeffs["nostril_width"]))
        _scale_about(d, X, Y, g["nose_c"], nw_amt, 0.3 * nw_amt,
                     0.65 * nw, 0.45 * nw)
    if coeffs.get("nose_length"):
        nw = g["nose_w"]
        _translate(d, X, Y, g["nose_c"], (0.0, coeffs["nose_length"] * fw), 0.55 * nw, 0.60 * nw)
    if coeffs.get("nose_tip_width"):
        nw = g["nose_w"]
        nt_amt = abs(float(coeffs["nose_tip_width"]))
        _scale_about(d, X, Y, g["nose_tip"], nt_amt, 0.15 * nt_amt,
                     0.38 * nw, 0.32 * nw)
    if coeffs.get("nose_bridge_width"):
        _apply_nose_bridge_width(d, X, Y, g, coeffs["nose_bridge_width"])
    if coeffs.get("midface_length"):
        _apply_midface(d, X, Y, g, coeffs["midface_length"] * fw)
    if coeffs.get("philtrum_length"):
        _apply_philtrum(d, X, Y, g, coeffs["philtrum_length"] * fw)
    if coeffs.get("mouth_width"):
        mw = g["mouth_w"]
        _scale_about(d, X, Y, g["mouth_c"], coeffs["mouth_width"], 0.0, 1.0 * mw, 0.5 * mw)
    if coeffs.get("lips_thin"):
        lh = max(g["lip_h"], 0.02 * fw)
        _scale_about(d, X, Y, g["lip_mid"], 0.12 * coeffs["lips_thin"], -coeffs["lips_thin"],
                     0.75 * g["mouth_w"], 0.70 * lh)
    if coeffs.get("upper_lip_thin"):
        _apply_upper_lip_thin(d, X, Y, g, coeffs["upper_lip_thin"])
    if coeffs.get("mouth_corner_droop"):
        _apply_mouth_corner_droop(d, X, Y, g, coeffs["mouth_corner_droop"] * fw)
    if coeffs.get("jaw_width") or coeffs.get("chin_length"):
        _apply_lower_face(d, X, Y, g,
                          jaw=coeffs.get("jaw_width") or 0.0,
                          chin=coeffs.get("chin_length") or 0.0,
                          cheek=0.0, asym=0.0, asym_side="left")
    if coeffs.get("cheek_puff"):
        _apply_cheek_puff(d, X, Y, g, coeffs["cheek_puff"])
    if coeffs.get("cheek_drop"):
        _apply_cheek_drop(d, X, Y, g, coeffs["cheek_drop"] * fw)
    if coeffs.get("cheekbone_prominence"):
        _apply_cheekbone_prominence(d, X, Y, g, coeffs["cheekbone_prominence"])
    if coeffs.get("lower_face_scale"):
        _apply_lower_face_scale(d, X, Y, g, coeffs["lower_face_scale"])
    if coeffs.get("double_chin"):
        _apply_double_chin(d, X, Y, g, coeffs["double_chin"] * fw)
    if coeffs.get("forehead_height"):
        # reuse the forehead block's geometry: hairline y-shift
        H = forehead_points(g["L"], 0.5)
        pts, vecs = list(H), []
        cx, fw = g["cx"], g["fw"]
        for pt in H:
            lat = np.clip((abs(pt[0] - cx) / (fw / 2) - 0.35) / 0.5, 0, 1)
            # same convention as build_field: vec_y = -forehead_height * fw  (neg height = hairline down)
            vecs.append([0.0, -coeffs["forehead_height"] * fw * (1.0 - 0.35 * lat)])
        for i in list(GROUPS["right_brow"]) + list(GROUPS["left_brow"]) + [33, 263, 133, 362]:
            pts.append(g["L"][i]); vecs.append([0.0, 0.0])
        _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.13 * fw, w0=0.2)



def _ala_width(L):
    """Nasal alar width (left-ala max x minus right-ala min x) in crop pixels."""
    ra, la = L[list(GROUPS["right_ala"])], L[list(GROUPS["left_ala"])]
    return float(la[:, 0].max() - ra[:, 0].min())


def _sanitize_ala_dxy(dxy, L):
    """Flip or zero horizontal landmark motions that would narrow the alae.

    Used for data-driven ordinary_dev priors / PCA modes so a component that
    shrinks the nostrils is never applied in that direction.
    """
    out = np.array(dxy, dtype=np.float64, copy=True)
    ids = [i for i in list(GROUPS["right_ala"]) + list(GROUPS["left_ala"]) if i < min(len(out), len(L))]
    if not ids:
        return out
    cx = float(0.5 * (L[ids, 0].min() + L[ids, 0].max()))
    for i in ids:
        # outward = away from the midline; inward horizontal motion is dropped (flipped to 0+outward)
        if L[i, 0] <= cx:
            if out[i, 0] > 0:      # person's right ala moving toward center
                out[i, 0] = -out[i, 0]
        else:
            if out[i, 0] < 0:      # person's left ala moving toward center
                out[i, 0] = -out[i, 0]
    return out


def _enforce_alae_non_narrowing(d, X, Y, g, size, tol=0.15):
    """Final smooth correction: if the field would narrow the alae, flare them back.

    Catches interactions (lf_warp, PCA residuals, stacked types) so every preset
    keeps 콧볼 / nasal alae the same width or wider, never narrower.
    Iterates because a single Gaussian kernel undershoots at the ala landmarks.
    """
    L = g["L"]
    ids = [i for i in list(GROUPS["right_ala"]) + list(GROUPS["left_ala"]) if i < len(L)]
    if not ids:
        return d
    nw = max(g["nose_w"], 1e-3)
    w0 = _ala_width(L)

    def current_width():
        disp = sample_field(d.astype(np.float32), L[ids], size)
        L2 = L.copy()
        L2[ids] = L[ids] + disp
        return _ala_width(L2)

    for _ in range(6):
        w1 = current_width()
        if w1 >= w0 - tol:
            return d
        deficit = w0 - w1
        # 1.5× boost offsets Gaussian falloff at the ala points (~0.6–0.8 weight).
        half = 0.5 * deficit * 1.55
        for side, sign in (("right_ala", -1.0), ("left_ala", 1.0)):
            c = L[list(GROUPS[side])].mean(0)
            _translate(d, X, Y, c, (sign * half, 0.0), 0.60 * nw, 0.50 * nw)
    return d


def _apply_ordinary_from_prior(d, X, Y, g, amt, rec, pca_mix, rng):
    """Kernel-regress a dense field from a 478-d landmark displacement prior (in 512-px crop)."""
    mean = np.asarray(rec["mean_dxy"], dtype=np.float64)
    if mean.shape[0] < 400:
        return
    dxy = mean.copy()
    pcs = rec.get("pca") or []
    mix = list(pca_mix or [])
    Lref = g["L"]
    dxy = _sanitize_ala_dxy(dxy, Lref)
    for k, pc in enumerate(pcs[:3]):
        z = mix[k] if k < len(mix) else float(np.clip(rng.normal(), -2, 2))
        arr = np.asarray(pc.get("dxy", pc), dtype=np.float64)
        scale = float(pc.get("scale", 1.0))
        if arr.shape != dxy.shape:
            continue
        arr = _sanitize_ala_dxy(arr, Lref)
        trial = dxy + z * scale * arr
        # if this signed mode would narrow the alae vs the mean-only field, flip it; reject if still narrower
        w_base = _ala_width(Lref + _sanitize_ala_dxy(dxy, Lref)[:len(Lref)])
        w_try = _ala_width(Lref + trial[:len(Lref)])
        if w_try < w_base - 0.25:
            z = -z
            trial = dxy + z * scale * arr
            w_try = _ala_width(Lref + trial[:len(Lref)])
            if w_try < w_base - 0.25:
                z = 0.0
                trial = dxy
        dxy = trial
    # prior was computed at some crop size (default 512); scale to this face's crop
    prior_size = float(rec.get("size", 512))
    # amt is already a multiplier around 1; also scale px by current / prior size
    # but landmarks in g are already in the current crop. Prior dxy is in prior crop px.
    # After alignment both should be comparable if size matches. Rescale:
    dxy = dxy * (g["L"].shape and 1.0)  # placeholders
    # Use current fw vs prior fw if provided
    if rec.get("fw"):
        dxy = dxy * (g["fw"] / float(rec["fw"]))
    else:
        # assume prior crop size
        # g landmarks are in `size` pixels; we don't have size here, use fw ratio only if fw given
        pass
    dxy = dxy * amt
    L = g["L"]
    # Never let a data-driven component narrow the alae: flip inward ala motion,
    # and drop any PCA mode whose leftover effect would still shrink them.
    dxy = _sanitize_ala_dxy(dxy, L)
    if _ala_width(L + dxy[:len(L)]) < _ala_width(L) - 0.25:
        # flip the whole residual ala block already ran; zero any remaining inward gap
        dxy = _sanitize_ala_dxy(dxy, L)
    # subsample control points (every k-th + key IDX) for a stable kernel
    key = set(IDX.values())
    for grp in GROUPS.values():
        if isinstance(grp, (list, tuple)):
            key.update(grp[:4])
    ids = sorted(i for i in key if i < min(len(L), len(dxy)))
    if len(ids) < 20:
        ids = list(range(0, min(len(L), len(dxy)), 8))
    pts = L[ids]
    vecs = dxy[ids]
    _kernel_reg(d, X, Y, pts, vecs, 0.10 * g["fw"], w0=0.20)


def jacobian_det(d, size):
    """det(I + grad d) of the restoration flow (>0 everywhere <=> smooth & fold-over free)."""
    h = size / d.shape[0]
    dxy, dxx = np.gradient(d[..., 0], h)
    dyy_, dyx = np.gradient(d[..., 1], h)
    return (1 + dxx) * (1 + dyy_) - dxy * dyx


def invert_flow(d, size, iters=30):
    """u with u(q) = -d(q + u(q)) (pull map for cv2.remap). Returns (u, max_residual_px)."""
    G = d.shape[0]
    X, Y, h = _grid(size, G)
    X, Y = X.astype(np.float32), Y.astype(np.float32)
    d = d.astype(np.float32)
    u = -d.copy()
    for _ in range(iters):
        gx = (X + u[..., 0] + 0.5) / h - 0.5
        gy = (Y + u[..., 1] + 0.5) / h - 0.5
        u = -cv2.remap(d, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gx = (X + u[..., 0] + 0.5) / h - 0.5
    gy = (Y + u[..., 1] + 0.5) / h - 0.5
    res = np.abs(u + cv2.remap(d, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)).max()
    return u, float(res)


def sample_field(d, pts, size):
    """Bilinear sample of a (G,G,2) field (output px) at (n,2) output-px points."""
    G = d.shape[0]
    h = size / G
    gx = ((pts[:, 0] + 0.5) / h - 0.5).astype(np.float32).reshape(-1, 1)
    gy = ((pts[:, 1] + 0.5) / h - 0.5).astype(np.float32).reshape(-1, 1)
    out = cv2.remap(d.astype(np.float32), gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 2)



def face_features(g):
    """Scalar shape cues (fractions of face width) used for realism clipping."""
    L, fw = g["L"], max(g["fw"], 1e-6)
    def vspan(ids):
        ys = L[list(ids), 1]
        return float(ys.max() - ys.min()) / fw
    brow_y = 0.5 * (g["L"][GROUPS["right_brow"], 1].mean() + g["L"][GROUPS["left_brow"], 1].mean())
    return dict(
        eye_w=0.5 * (g["eye_w"]["right"] + g["eye_w"]["left"]) / fw,
        eye_h=0.5 * (vspan(GROUPS["right_eye"]) + vspan(GROUPS["left_eye"])),
        philtrum=g["philtrum_h"] / fw,
        mouth_w=g["mouth_w"] / fw,
        midface=abs(g["mouth_c"][1] - g["eye_line"]) / fw,
        lip_h=g["lip_h"] / fw,
        nose_w=g["nose_w"] / fw,
        nose_len=abs(g["nose_tip"][1] - g["eye_line"]) / fw,
        chin_len=abs(L[IDX["CHIN"], 1] - g["mouth_c"][1]) / fw,
        jaw_gonion=abs(L[288, 0] - L[58, 0]) / fw,
        brow_gap=abs(g["eye_line"] - brow_y) / fw,
        forehead=abs(L[IDX["FOREHEAD_TOP"], 1] - g["eye_line"]) / fw,
        face_w=abs(L[280, 0] - L[50, 0]) / fw,
        face_len=abs(L[IDX["CHIN"], 1] - L[IDX["FOREHEAD_TOP"], 1]) / fw,
    )


_REAL_PRIOR = None
_REAL_PRIOR_CACHE = {}

# Features measured in face-width units. Tight MediaPipe stds (nose tip, under-chin)
# would otherwise cap the whole field. Floor keeps 2.75σ in a plausible millimetre
# range, and double_chin is allowed a higher z so a heavy/obesity-level tail can show.
MIN_CLIP_STD = 0.012
FEATURE_SIGMA_BONUS = {
    "double_chin": 1.75, "face_w": 0.45, "face_len": 0.25,
    "forehead": 0.70, "forehead_w": 0.70,   # update12: allow a clearly larger/wider forehead
    "cheek_w": 0.45, "zygoma_prom": 0.45,   # mild looseness so width is not clipped out
}
# Used when the loaded prior has no entry (new update9 cues, or a slim prior).
DEFAULT_FEAT_STATS = {
    "face_w": (0.78, 0.040),
    "face_len": (1.32, 0.070),
    "face_wh": (0.60, 0.045),
    "forehead": (0.353, 0.050),
    "third_fh": (0.30, 0.040),
    "third_mid": (0.36, 0.040),
    "third_low": (0.34, 0.040),
    "chin_tip": (0.22, 0.030),
    "chin_jut": (0.26, 0.035),
    "nose_dev": (0.015, 0.012),
    "mouth_tilt": (0.000, 0.012),
    "mouth_shift": (0.000, 0.012),
}


def _direction_prior_candidates(gender=""):
    """Places we look for direction_prior_{gender}.json (CelebA ordinary stds)."""
    here = Path(__file__).resolve().parent
    cwd = Path.cwd()
    g = gender if gender in ("male", "female") else "all"
    names = [f"direction_prior_{g}.json"]
    if g != "all":
        names.append("direction_prior_all.json")
    folders = [here, cwd, cwd / "fdlib", cwd / "face_distort" / "fdlib", here.parent]
    seen, out = set(), []
    for folder in folders:
        for name in names:
            cand = folder / name
            key = str(cand.resolve()) if cand.exists() else str(cand)
            if key in seen:
                continue
            seen.add(key)
            out.append(cand)
    return out


def load_real_prior(path=None, gender=""):
    """Feature mean/std for realism clipping.

    Prefers CelebA ordinary stds in direction_prior_{gender}.json (written by
    estimate_ordinary_dev.py). Falls back to the bundled 29-portrait prior.
    """
    global _REAL_PRIOR
    cache_key = (str(path or ""), gender or "")
    if cache_key in _REAL_PRIOR_CACHE:
        rec = _REAL_PRIOR_CACHE[cache_key]
        _REAL_PRIOR = rec
        return rec if rec else None

    def _store(prior):
        global _REAL_PRIOR
        _REAL_PRIOR_CACHE[cache_key] = prior
        _REAL_PRIOR = prior
        return prior

    import json
    if path:
        path = Path(path)
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            prior = _prior_from_direction_rec(rec) or rec
            if isinstance(prior, dict):
                prior["_path"] = str(path)
            return _store(prior)
        return _store(False)

    for cand in _direction_prior_candidates(gender):
        if not cand.is_file():
            continue
        with open(cand, encoding="utf-8") as f:
            rec = json.load(f)
        prior = _prior_from_direction_rec(rec)
        if prior:
            prior["_path"] = str(cand)
            return _store(prior)
        # file existed but wasn't a direction JSON — keep looking

    path = Path(__file__).resolve().parent / "real_face_prior.json"
    if not path.is_file():
        return _store(False)
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    # 29-portrait stds are tight; leave clip_std = raw std (n_sigma is 2.75 now)
    for k, v in rec.items():
        if isinstance(v, dict) and "std" in v:
            v["clip_std"] = float(v["std"])
    rec["_path"] = str(path)
    rec["inflate"] = 1.0
    rec["source"] = "bundled_29_portraits"
    rec["n"] = rec.get("n", 29)
    return _store(rec)


def _prior_from_direction_rec(rec):
    """Build a clip prior {feature: {mean, std, clip_std}} from a direction JSON."""
    if not isinstance(rec, dict):
        return None
    comp = None
    if "comparisons" in rec:
        key = rec.get("primary") or "attractive_vs_ordinary"
        comp = (rec.get("comparisons") or {}).get(key)
    elif any(isinstance(v, dict) and "mean_ordinary" in v for v in rec.values()):
        comp = rec
    if not comp:
        return None
    prior = {"n": rec.get("n_ordinary") or rec.get("n", 0), "source": rec.get("source", "direction_prior")}
    seen = set()
    for _param, v in comp.items():
        if not isinstance(v, dict) or not v.get("feature"):
            continue
        feat = v["feature"]
        if feat in seen:
            continue
        mo = v.get("mean_ordinary")
        so = v.get("std_ordinary")
        if mo is None or so is None or float(so) <= 0:
            continue
        seen.add(feat)
        prior[feat] = dict(mean=float(mo), std=float(so), clip_std=float(so),
                           mean_attractive=v.get("mean_attractive"))
    return prior if len(seen) >= 4 else None


def feature_zmax(g, prior=None, n_sigma=2.5):
    """Max |z| of face_features(g) under the real-face prior. Returns (zmax, detail)."""
    global _REAL_PRIOR
    if prior is None:
        if _REAL_PRIOR is None:
            load_real_prior()
        prior = _REAL_PRIOR if _REAL_PRIOR else None
    if not prior:
        return 0.0, {}
    try:
        from .directions import shape_features as _shape_features
        feats = _shape_features(g)
    except Exception:
        feats = face_features(g)
    zmax, detail = 0.0, {}
    for k, v in feats.items():
        rec = prior.get(k) or {}
        raw = float(rec.get("clip_std") or rec.get("std") or 0)
        if raw <= 0:
            fb = DEFAULT_FEAT_STATS.get(k)
            if not fb:
                continue  # no prior for this feature — do not invent a 1e-6 std
            mu_fb, raw = fb
            rec = {"mean": mu_fb, "std": raw}
        std = max(raw, MIN_CLIP_STD)
        mu = float(rec.get("mean", v))
        z = abs(v - mu) / std
        detail[k] = round(float(z), 3)
        if z > zmax:
            zmax = float(z)
    return zmax, detail


def clip_field_to_real_range(d, g, lm, size, n_sigma=2.5, prior=None,
                             only_features=None, ignore_features=None):
    """Uniformly scale `d` so the warped face stays in a realistic feature range.

    Per feature the allowed |z| is max(n_sigma + bonus, z_original) plus a
    small slack. A feature that does not get worse than the original (plus
    slack) is never a reason to shrink the whole field.

    `only_features`: if set, only these shape-feature names can trigger a clip.
    `ignore_features`: these names never trigger a clip (e.g. so a strong eye
    warp is not scaled down just because nose width already sat near the cap).
    Returns (d_scaled, scale, info).
    """
    if not n_sigma or n_sigma <= 0:
        return d, 1.0, {"zmax": None, "clipped": False}
    z0, det0 = feature_zmax(g, prior=prior, n_sigma=n_sigma)
    slack = 0.20  # σ; numerical + tiny coupled movement
    only = set(only_features) if only_features else None
    ignore = set(ignore_features or ())

    def _ok(name):
        if name in ignore:
            return False
        if only is not None and name not in only:
            return False
        return True

    def _violation(scale):
        lm2 = lm + sample_field(d * scale, lm, size)
        z, detail = feature_zmax(face_geometry(lm2), prior=prior, n_sigma=n_sigma)
        worst = 0.0
        worst_k = None
        for k, zw in detail.items():
            if not _ok(k):
                continue
            z_orig = float(det0.get(k, 0.0))
            if float(zw) <= z_orig + slack:
                continue
            allowed = max(float(n_sigma) + FEATURE_SIGMA_BONUS.get(k, 0.0), z_orig) + slack
            ratio = float(zw) / allowed if allowed > 1e-9 else 0.0
            if ratio > worst:
                worst, worst_k = ratio, k
        return worst, z, detail, worst_k

    worst1, z1, det1, k1 = _violation(1.0)
    if worst1 <= 1.0:
        return d, 1.0, {"zmax": round(z1, 3), "clipped": False, "detail": det1,
                        "z_orig": round(z0, 3), "worst_feat": k1}
    lo, hi = 0.08, 1.0
    best_det, best_k = det1, k1
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        worst, z, det, wk = _violation(mid)
        if worst <= 1.0:
            lo, best_det, best_k = mid, det, wk
        else:
            hi = mid
    worst, z, det, wk = _violation(lo)
    scale = float(lo)
    if scale < 0.30:
        scale = float(np.clip(1.0 / max(worst1, 1e-6), 0.40, 0.95))
        worst, z, det, wk = _violation(scale)
        best_det, best_k = det, wk
    return (d * scale).astype(np.float32), scale, {
        "zmax": round(float(z), 3), "clipped": True, "scale": round(float(scale), 3),
        "zmax_before": round(z1, 3), "z_orig": round(z0, 3),
        "violation_before": round(float(worst1), 3), "detail": best_det,
        "worst_feat": best_k or k1,
    }


# Groups used by build_and_clip_grouped so a strong eye / mid-face-length /
# asymmetry warp is not globally scaled down by a tight nose-width or jaw cap
# (and conversely, raising those axes does not shrink the jaw/alae field).
LENGTH_KEYS = frozenset({
    "nose_length", "philtrum_length", "chin_length", "chin_tip_length",
    "chin_protrusion", "midface_length",
    "lower_face_scale", "nose_vertical", "mouth_vertical",
})
EMPH_KEYS = frozenset({
    "eye_width", "eye_opening", "eye_size", "eye_height", "eye_tilt",
    "eye_tilt_asym", "eye_distance", "eye_vertical",
    "eye_asym_shift", "eye_asym_scale", "eye_asym_opening",
    "nose_deviate", "nose_axis_tilt", "nose_ala_asym",
    "brow_height_asym", "mouth_corner_asym", "mouth_tilt", "mouth_shift",
    "upper_lip_asym", "chin_shift",
})
# Width is its own group so stacked length warps cannot scale it down
# (the model already fixes height well and was leaving width behind).
WIDTH_KEYS = frozenset({
    "face_width",
})
# Forehead / global length / thirds — separate from midface+philtrum so a
# tight midface cap does not kill the hairline or H:W axes.
RATIO_KEYS = frozenset({
    "forehead_height", "forehead_width", "face_length", "face_thirds",
    "hairline_recede",   # v8.4m3 male-only (never active for female)
})
LENGTH_FEATS = frozenset({
    "nose_len", "philtrum", "chin_len", "chin_tip", "chin_jut",
    "midface", "lower_face", "nose_y", "mouth_y",
})
EMPH_FEATS = frozenset({
    "eye_w", "eye_h", "eye_dist", "eye_tilt", "eye_y",
    "nose_dev", "mouth_tilt", "mouth_shift",
})
WIDTH_FEATS = frozenset({
    "face_w", "cheek_w", "zygoma_prom",
})
RATIO_FEATS = frozenset({
    "forehead", "forehead_w", "face_len", "face_wh",
    "third_fh", "third_mid", "third_low",
})


def _params_for_keys(P, keys):
    """Copy of P with numeric distortion amounts zeroed except `keys` (flags kept)."""
    keep = set(keys)
    Q = dict(P)
    skip = {
        "active", "reversed", "force_sign", "sample_all", "gender", "ordinary_pca",
        "lf_warp_seed", "severity", "force_ala_widen", "bilat_asym", "cheek_puff_asym",
        "field_scale", "face_aspect_mode", "thirds_long", "thirds_short",
        "width_follow", "morph_scale", "flat_jawline_damp",
        "width_asym", "width_asym_prob", "width_asym_weak_mul", "width_asym_floor",
        "width_asym_tier",
    }
    for k, v in list(Q.items()):
        if k in skip or k.endswith("_side") or k.endswith("_seed"):
            continue
        if isinstance(v, (int, float, np.integer, np.floating)) and k not in keep:
            Q[k] = 0.0
    # morph_deltas is a dict: it would otherwise be copied into every group
    # and applied five times. Only the core group may keep it.
    if "region_morph" not in keep:
        Q.pop("morph_deltas", None)
    return Q


def build_and_clip_grouped(g, P, lm, size, G, fh_factor, n_sigma, prior=None):
    """Build three fields (core / mid-lower length / eyes+asymmetry), clip each
    against its own feature set, and add them. Returns (d, rscale_info, info).

    `rscale` is a convenience scalar (min of the three group scales) for logs.
    """
    other = LENGTH_KEYS | EMPH_KEYS | WIDTH_KEYS | RATIO_KEYS
    active = list(P.get("active") or [k for k, v in P.items()
                                      if isinstance(v, (int, float, np.floating)) and v])
    core_keys = [k for k in active if k not in other]
    if P.get("morph_deltas") and "region_morph" not in core_keys:
        core_keys = list(core_keys) + ["region_morph"]
    length_keys = [k for k in active if k in LENGTH_KEYS]
    emph_keys = [k for k in active if k in EMPH_KEYS]
    width_keys = [k for k in active if k in WIDTH_KEYS]
    ratio_keys = [k for k in active if k in RATIO_KEYS]
    n_sigma = float(n_sigma or 0)

    def _one(keys, only, ignore, nsig):
        if not keys:
            return None, 1.0, {}
        d = build_field(g, _params_for_keys(P, keys), size, G, fh_factor)
        if n_sigma > 0:
            d, sc, info = clip_field_to_real_range(
                d, g, lm, size, n_sigma=nsig, prior=prior,
                only_features=only, ignore_features=ignore)
        else:
            sc, info = 1.0, {"clipped": False}
        return d.astype(np.float32), float(sc), info

    ignore_core = LENGTH_FEATS | EMPH_FEATS | WIDTH_FEATS | RATIO_FEATS
    d0, s0, i0 = _one(core_keys, None, ignore_core, n_sigma)
    d1, s1, i1 = _one(length_keys, LENGTH_FEATS, EMPH_FEATS | WIDTH_FEATS | RATIO_FEATS, n_sigma + 0.25)
    d2, s2, i2 = _one(emph_keys, EMPH_FEATS, LENGTH_FEATS | WIDTH_FEATS | RATIO_FEATS, n_sigma + 0.50)
    d3, s3, i3 = _one(width_keys, WIDTH_FEATS, LENGTH_FEATS | EMPH_FEATS | RATIO_FEATS, n_sigma + 0.25)
    d4, s4, i4 = _one(ratio_keys, RATIO_FEATS, LENGTH_FEATS | EMPH_FEATS | WIDTH_FEATS, n_sigma + 0.25)

    parts = [d for d in (d0, d1, d2, d3, d4) if d is not None]
    if not parts:
        G = G or size // 2
        d = np.zeros((G, G, 2), np.float32)
    else:
        d = parts[0].copy()
        for p_ in parts[1:]:
            d += p_
    scales = [s for s, dd in ((s0, d0), (s1, d1), (s2, d2), (s3, d3), (s4, d4)) if dd is not None]
    rscale = float(min(scales) if scales else 1.0)
    zmaxes = [i.get("zmax") for i in (i0, i1, i2, i3, i4) if i.get("zmax") is not None]
    def _ginfo(ii):
        return {k: ii.get(k) for k in ("clipped", "scale", "worst_feat", "zmax", "violation_before")}
    info = {
        "clipped": bool(i0.get("clipped") or i1.get("clipped") or i2.get("clipped")
                        or i3.get("clipped") or i4.get("clipped")),
        "scale": round(rscale, 3),
        "rscale_core": round(s0, 3),
        "rscale_length": round(s1, 3),
        "rscale_emph": round(s2, 3),
        "rscale_width": round(s3, 3),
        "rscale_ratio": round(s4, 3),
        "zmax": None if not zmaxes else round(float(max(zmaxes)), 3),
        "z_orig": i0.get("z_orig"),
        "worst_feat": (i3.get("worst_feat") or i4.get("worst_feat") or i2.get("worst_feat")
                       or i1.get("worst_feat") or i0.get("worst_feat")),
        "core": _ginfo(i0), "length": _ginfo(i1), "emph": _ginfo(i2),
        "width": _ginfo(i3), "ratio": _ginfo(i4),
    }
    return d.astype(np.float32), rscale, info




def scale_field_to_jac(d, size, min_jac=0.5, min_scale=0.08, max_iter=14):
    """Largest uniform scale of `d` whose min Jacobian stays above `min_jac`.

    Binary search, then a short shrink if even `min_scale` still folds.
    Returns (scaled_field, scale, min_jacobian).
    """
    d = np.asarray(d, np.float32)
    j = float(jacobian_det(d, size).min())
    if j > float(min_jac):
        return d, 1.0, j
    lo, hi = float(min_scale), 1.0
    best = (d * lo).astype(np.float32)
    best_s, best_j = lo, float(jacobian_det(best, size).min())
    for _ in range(int(max_iter)):
        mid = 0.5 * (lo + hi)
        jm = float(jacobian_det(d * mid, size).min())
        if jm > float(min_jac):
            best, best_s, best_j = (d * mid).astype(np.float32), mid, jm
            lo = mid
        else:
            hi = mid
    s, jm = best_s, best_j
    while jm <= float(min_jac) and s > 0.02:
        s *= 0.7
        jm = float(jacobian_det(d * s, size).min())
        best, best_s, best_j = (d * s).astype(np.float32), s, jm
    return best, float(best_s), float(best_j)


def apply_pull_map(img_ws, u, size, ss, interp=cv2.INTER_LANCZOS4):
    """SINGLE cv2.remap of the working-resolution image (size*ss) with pull field u (output px,
    grid resolution). Then area-downsample by ss to the output size."""
    W = size * ss
    uw = cv2.resize(u, (W, W), interpolation=cv2.INTER_CUBIC) * ss
    xs = np.arange(W, dtype=np.float32)
    mapx = xs[None, :] + uw[..., 0]
    mapy = xs[:, None] + uw[..., 1]
    out = cv2.remap(img_ws, mapx, mapy, interp, borderMode=cv2.BORDER_REFLECT)
    if ss > 1:
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return out


def face_mask(lm, size, G, blur_frac=0.10):
    """Soft face-region mask on the (G,G) grid (oval hull + hairline extrapolation, blurred)."""
    pts = np.concatenate([lm[GROUPS["face_oval"]], forehead_points(lm, 0.5)]).astype(np.float32)
    m = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(pts).astype(np.int32)), 255)
    fw = abs(lm[IDX["L_EAR"], 0] - lm[IDX["R_EAR"], 0])
    m = cv2.GaussianBlur(m, (0, 0), blur_frac * fw).astype(np.float32) / 255
    return cv2.resize(m, (G, G), interpolation=cv2.INTER_AREA)


def jitter_field(rng, lm, size, G, amp_px):
    """Tiny smooth random pull field (sigma ~ amp_px) restricted to the face region.
    Used to give the GT image (and identity-pair inputs) the same resampling treatment as x."""
    noise = rng.normal(size=(2, 5, 5)).astype(np.float32)
    u = np.stack([cv2.resize(n, (G, G), interpolation=cv2.INTER_CUBIC) for n in noise], -1)
    u *= amp_px / max(float(u.std()), 1e-6)
    return (u * face_mask(lm, size, G)[..., None]).astype(np.float32)
