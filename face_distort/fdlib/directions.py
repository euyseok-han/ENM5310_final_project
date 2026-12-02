"""Data-driven distortion directions (Attractive=-1 vs +1) and reverse-mix helpers.

A direction prior JSON records, per gender and per distortion, Cohen's d of the
matching shape feature (ordinary minus attractive) and the resulting sampling
mode: pos / neg / signed. |d| below `d_threshold` (default 0.1) is two-sided.

Hand-coded signs in DEFAULT_SPEC are a fallback only, used when the JSON is
absent (a warning is printed once).
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np

from .landmarks import GROUPS, IDX

# param -> (feature_name, feature_sign)
# feature_sign = +1 if a positive distortion parameter *increases* that feature.
FEATURE_FOR_PARAM = {
    "eye_size": ("eye_w", +1),
    "eye_width": ("eye_w", +1),
    "eye_opening": ("eye_h", +1),
    "eye_height": ("eye_h", +1),
    "eye_distance": ("eye_dist", +1),
    "eye_tilt": ("eye_tilt", +1),          # +param = more droop (outer corner lower)
    "eye_vertical": ("eye_y", +1),
    "eye_asym_opening": ("eye_h", +1),
    "brow_eye_gap": ("brow_gap", +1),      # +param = brows up, larger gap
    "brow_tilt": ("brow_tilt", +1),
    "brow_arch": ("brow_flat", +1),
    "brow_height_asym": ("brow_gap", +1),
    "nostril_width": ("nose_w", +1),
    "nose_length": ("nose_len", +1),
    "nose_tip_width": ("nose_tip_w", +1),
    "nose_bridge_width": ("nose_bridge_w", +1),
    "midface_length": ("midface", +1),
    "philtrum_length": ("philtrum", +1),
    "mouth_width": ("mouth_w", +1),
    "lips_thin": ("lip_h", -1),            # +param thins lips
    "upper_lip_thin": ("upper_lip_h", -1),
    "lower_lip_thin": ("lower_lip_h", -1),
    "mouth_corner_droop": ("corner_droop", +1),
    "mouth_corner_asym": ("corner_droop", +1),
    "mouth_vertical": ("mouth_y", +1),
    "jaw_width": ("jaw_gonion", +1),
    "chin_length": ("chin_len", +1),
    "chin_tip_length": ("chin_tip", +1),
    "chin_protrusion": ("chin_jut", +1),
    "chin_width": ("chin_w", +1),
    "chin_shift": ("jaw_gonion", +1),
    "gonial_angle": ("gonial", +1),
    "cheek_width": ("cheek_w", +1),
    "cheek_drop": ("cheek_drop", +1),      # +param = lower zygoma
    "cheek_puff": ("cheek_puff", +1),
    "cheekbone_prominence": ("zygoma_prom", +1),
    "cheekbone_protrusion": ("zygoma_prom", +1),
    "cheekbone_pointed": ("zygoma_point", +1),
    "lower_face_scale": ("lower_face", +1),
    "nose_vertical": ("nose_y", +1),
    "nose_ala_asym": ("nose_w", +1),
    "face_width": ("face_w", +1),
    "face_length": ("face_len", +1),
    "face_thirds": ("third_mid", +1),
    "double_chin": ("double_chin", +1),
    "forehead_height": ("forehead", +1),   # +param = taller forehead (hairline up)
    "forehead_width": ("forehead_w", +1),
    "nose_axis_tilt": ("nose_dev", +1),
    "mouth_tilt": ("mouth_tilt", +1),
    "mouth_shift": ("mouth_shift", +1),
    "upper_lip_asym": ("mouth_tilt", +1),
}

# Types with no stable scalar 'ugly' axis — stay signed (or leftover default).
NO_FEATURE_PARAMS = (
    "eye_asym_shift", "eye_asym_scale", "eye_tilt_asym", "nose_deviate",
    "face_asymmetry", "face_lf_warp", "ordinary_dev",
)

_WARNED_MISSING = set()


def shape_features(g):
    """Scalar shape cues (fractions of face width) used for direction stats."""
    L, fw = g["L"], max(g["fw"], 1e-6)
    cx = g["cx"]

    def vspan(ids):
        ys = L[list(ids), 1]
        return float(ys.max() - ys.min()) / fw

    def hspan(ids):
        xs = L[list(ids), 0]
        return float(xs.max() - xs.min()) / fw

    brow_y = 0.5 * (L[GROUPS["right_brow"], 1].mean() + L[GROUPS["left_brow"], 1].mean())
    # canthal tilt: outer corner minus inner corner, in y (positive = droop)
    r_tilt = (L[IDX["R_EYE_OUT"], 1] - L[IDX["R_EYE_IN"], 1]) / fw
    l_tilt = (L[IDX["L_EYE_OUT"], 1] - L[IDX["L_EYE_IN"], 1]) / fw
    # mouth corners relative to the upper-lip midpoint (positive = corners sit lower = droop).
    # Not vs mouth_c, which is itself the average of the two corners and would be ~0.
    corner_droop = (0.5 * (L[IDX["MOUTH_R"], 1] + L[IDX["MOUTH_L"], 1]) - L[IDX["LIP_UP"], 1]) / fw
    upper_lip_h = abs(g["mouth_c"][1] - L[IDX["LIP_UP"], 1]) / fw
    # zygoma lateral prominence (pts 50 / 280) and how high they sit vs mid-cheek
    zyg_r, zyg_l = L[50], L[280]
    zygoma_prom = 0.5 * (abs(zyg_r[0] - cx) + abs(zyg_l[0] - cx)) / fw
    mid_cheek_y = 0.5 * (L[205, 1] + L[425, 1])
    cheek_drop = (0.5 * (zyg_r[1] + zyg_l[1]) - g["eye_line"]) / fw
    cheek_w = 0.5 * (abs(L[GROUPS["right_cheek"], 0].mean() - cx)
                     + abs(L[GROUPS["left_cheek"], 0].mean() - cx)) / fw
    # buccal / jowl outwardness (puff)
    cheek_puff = 0.5 * (abs(L[205, 0] - cx) + abs(L[425, 0] - cx)) / fw
    # submental fullness: under-chin points vs chin tip, downward
    # 199/419 are approximate; use jaw under-chin 148/176/377/400
    under = L[[148, 176, 377, 400], 1].mean()
    double_chin = (under - L[IDX["CHIN"], 1]) / fw
    lower_face = abs(L[IDX["CHIN"], 1] - g["subnasale"][1]) / fw if "subnasale" in g else \
        abs(L[IDX["CHIN"], 1] - g["nose_c"][1]) / fw
    # forehead width from oval top corners (21 / 251 are sides of forehead_oval)
    fh_ids = GROUPS["forehead_oval"]
    forehead_w = hspan(fh_ids)
    # nose tip / bridge width
    nose_tip_w = hspan(GROUPS["nose_tip"])
    br = L[GROUPS["nose_bridge"]]
    nose_bridge_w = float(br[:, 0].max() - br[:, 0].min()) / fw
    eye_dist = abs(g["eye_c"]["left"][0] - g["eye_c"]["right"][0]) / fw
    mid_x = 0.5 * (g["eye_c"]["left"][0] + g["eye_c"]["right"][0])
    y_hair_sf = float(L[IDX["FOREHEAD_TOP"], 1])
    y_brow_sf = float(brow_y)
    face_h_sf = abs(L[IDX["CHIN"], 1] - y_hair_sf)

    return dict(
        eye_w=0.5 * (g["eye_w"]["right"] + g["eye_w"]["left"]) / fw,
        eye_h=0.5 * (vspan(GROUPS["right_eye"]) + vspan(GROUPS["left_eye"])),
        eye_dist=eye_dist,
        eye_tilt=0.5 * (r_tilt + l_tilt),
        philtrum=g["philtrum_h"] / fw,
        mouth_w=g["mouth_w"] / fw,
        midface=abs(g["mouth_c"][1] - g["eye_line"]) / fw,
        lip_h=g["lip_h"] / fw,
        upper_lip_h=upper_lip_h,
        corner_droop=float(corner_droop),
        nose_w=g["nose_w"] / fw,
        nose_len=abs(g["nose_tip"][1] - g["eye_line"]) / fw,
        nose_tip_w=nose_tip_w,
        nose_bridge_w=nose_bridge_w,
        chin_len=abs(L[IDX["CHIN"], 1] - g["mouth_c"][1]) / fw,
        jaw_gonion=abs(L[288, 0] - L[58, 0]) / fw,
        brow_gap=abs(g["eye_line"] - brow_y) / fw,
        forehead=abs(L[IDX["FOREHEAD_TOP"], 1] - g["eye_line"]) / fw,
        forehead_w=forehead_w,
        cheek_w=cheek_w,
        cheek_drop=float(cheek_drop),
        cheek_puff=cheek_puff,
        zygoma_prom=zygoma_prom,
        lower_face=lower_face,
        double_chin=float(double_chin),
        face_w=abs(L[280, 0] - L[50, 0]) / fw,
        face_len=abs(L[IDX["CHIN"], 1] - L[IDX["FOREHEAD_TOP"], 1]) / fw,
        face_wh=(abs(L[280, 0] - L[50, 0]) / max(abs(L[IDX["CHIN"], 1] - L[IDX["FOREHEAD_TOP"], 1]), 1e-6)),
        third_fh=abs(y_brow_sf - y_hair_sf) / max(face_h_sf, 1e-6),
        third_mid=abs(g["subnasale"][1] - y_brow_sf) / max(face_h_sf, 1e-6),
        third_low=abs(L[IDX["CHIN"], 1] - g["subnasale"][1]) / max(face_h_sf, 1e-6),
        chin_tip=abs(L[IDX["CHIN"], 1] - L[175, 1]) / fw if 175 < len(L) else abs(L[IDX["CHIN"], 1] - g["mouth_c"][1]) / fw,
        chin_jut=(abs(L[IDX["CHIN"], 1] - g["mouth_c"][1]) / fw
                  + 0.35 * abs(L[176, 0] - L[400, 0]) / fw if 400 < len(L) else 0.0),
        nose_dev=(abs(L[IDX["NOSE_TIP"], 0] - mid_x) + abs(L[195, 0] - mid_x)) / (2.0 * fw),
        mouth_tilt=float(L[IDX["MOUTH_L"], 1] - L[IDX["MOUTH_R"], 1]) / fw,
        mouth_shift=float(g["mouth_c"][0] - mid_x) / fw,
    )


def cohens_d(ordinary, attractive):
    """Cohen's d of (ordinary - attractive) with pooled sample std. nan if too small."""
    a = np.asarray(attractive, float)
    b = np.asarray(ordinary, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    sp2 = ((len(a) - 1) * s1 ** 2 + (len(b) - 1) * s2 ** 2) / (len(a) + len(b) - 2)
    sp = float(np.sqrt(max(sp2, 1e-18)))
    return float((b.mean() - a.mean()) / sp)


def mode_from_d(cohens, feature_sign=1, threshold=0.1):
    """Map Cohen's d (ordinary - attractive) on a feature to a distortion mode."""
    if not np.isfinite(cohens):
        return "signed", False, float("nan")
    effect = float(cohens) * float(feature_sign)
    if abs(effect) < float(threshold):
        return "signed", False, effect
    return ("pos" if effect > 0 else "neg"), True, effect


def compare_feature_groups(feats_ordinary, feats_attractive, threshold=0.1):
    """Return {param: stats} for every mapped distortion."""
    out = {}
    # union of feature keys
    keys = set()
    if feats_ordinary:
        keys |= set(feats_ordinary[0])
    if feats_attractive:
        keys |= set(feats_attractive[0])
    by_param = {}
    for param, (feat, sign) in FEATURE_FOR_PARAM.items():
        o = np.array([f[feat] for f in feats_ordinary if feat in f], float)
        a = np.array([f[feat] for f in feats_attractive if feat in f], float)
        d = cohens_d(o, a)
        mode, sig, effect = mode_from_d(d, sign, threshold)
        by_param[param] = dict(
            feature=feat,
            feature_sign=int(sign),
            n_ordinary=int(len(o)),
            n_attractive=int(len(a)),
            mean_ordinary=float(o.mean()) if len(o) else None,
            mean_attractive=float(a.mean()) if len(a) else None,
            std_ordinary=float(o.std(ddof=1)) if len(o) > 1 else None,
            std_attractive=float(a.std(ddof=1)) if len(a) > 1 else None,
            cohens_d=None if not np.isfinite(d) else round(d, 4),
            param_effect=None if not np.isfinite(effect) else round(effect, 4),
            mode=mode,
            significant=bool(sig),
        )
    for param in NO_FEATURE_PARAMS:
        by_param[param] = dict(
            feature=None, feature_sign=0, cohens_d=None, param_effect=None,
            mode="signed", significant=False, note="no stable scalar feature; left two-sided",
        )
    return by_param


def modes_from_comparison(comparison):
    return {k: v["mode"] for k, v in comparison.items()}


def format_direction_table(rec, comparison_key=None):
    """Pretty text table of a direction_prior JSON record (or a comparison dict)."""
    if "comparisons" in rec:
        keys = [comparison_key] if comparison_key else list(rec["comparisons"])
        blocks = []
        header = (
            f"gender={rec.get('gender')}  threshold={rec.get('d_threshold')}  "
            f"source={rec.get('source', '')}"
        )
        if rec.get("n_attractive") is not None:
            header += (f"  n_attr={rec.get('n_attractive')}  n_ord={rec.get('n_ordinary')}"
                       f"  n_celeb={rec.get('n_celeb')}")
        blocks.append(header)
        for ck in keys:
            comp = rec["comparisons"].get(ck) or {}
            blocks.append(f"\n[{ck}]")
            blocks.append(_format_comp(comp, rec.get("modes") if ck == rec.get("primary") else None))
        if rec.get("modes"):
            blocks.append("\nApplied modes (primary={}):".format(rec.get("primary")))
            blocks.append(", ".join(f"{k}={v}" for k, v in rec["modes"].items()))
        return "\n".join(blocks)
    return _format_comp(rec, None)


def _format_comp(comp, applied_modes=None):
    lines = [
        f"{'param':24s} {'feature':14s} {'mean_attr':>10s} {'mean_ord':>10s} "
        f"{'d':>7s} {'mode':>7s} {'sig':>4s}"
    ]
    lines.append("-" * 82)
    for k, v in comp.items():
        if not isinstance(v, dict):
            continue
        ma = v.get("mean_attractive")
        mo = v.get("mean_ordinary")
        d = v.get("cohens_d")
        mode = (applied_modes or {}).get(k, v.get("mode", ""))
        sig = "yes" if v.get("significant") else "no"
        feat = v.get("feature") or "-"
        def _f(x, w=10):
            return f"{x:{w}.4f}" if isinstance(x, (int, float)) and x is not None else f"{'—':>{w}s}"
        lines.append(
            f"{k:24s} {feat:14s} {_f(ma)} {_f(mo)} {_f(d, 7)} {mode:>7s} {sig:>4s}"
        )
    return "\n".join(lines)


def parse_force_sign(items):
    """Parse ['nostril_width=+', 'eye_size=-'] -> {'nostril_width':'pos', 'eye_size':'neg'}."""
    alias = {
        "+": "pos", "pos": "pos", "plus": "pos", "wider": "pos", "positive": "pos",
        "-": "neg", "neg": "neg", "minus": "neg", "negative": "neg",
        "signed": "signed", "+-": "signed", "pm": "signed", "both": "signed",
    }
    out = {}
    for tok in items or []:
        tok = str(tok).strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(
                f"bad --force-sign token {tok!r}; expected name=+ or name=- or name=signed"
            )
        k, v = tok.split("=", 1)
        k, v = k.strip(), v.strip().lower()
        if v not in alias:
            raise ValueError(f"bad --force-sign value {v!r} for {k}")
        out[k] = alias[v]
    return out


def default_prior_path(gender="all"):
    g = gender if gender in ("male", "female") else "all"
    return Path(__file__).with_name(f"direction_prior_{g}.json")


def load_direction_prior(gender="all", path=None):
    """Load direction_prior_{gender}.json. Returns None if missing."""
    candidates = []
    if path:
        candidates.append(Path(path))
    g = gender if gender in ("male", "female") else "all"
    here = Path(__file__).resolve().parent
    candidates.extend([
        here / f"direction_prior_{g}.json",
        here / "direction_prior_all.json",
    ])
    # de-dupe while preserving order
    seen, files = set(), []
    for p in candidates:
        s = str(p.resolve()) if p else ""
        if s and s not in seen:
            seen.add(s)
            files.append(Path(s))
    for p in files:
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            rec["_path"] = str(p)
            return rec
    return None


def warn_missing_prior(gender="all"):
    key = gender or "all"
    if key in _WARNED_MISSING:
        return
    _WARNED_MISSING.add(key)
    print(
        f"warning: no direction prior JSON for gender={key} "
        f"(looked for {default_prior_path(key)}). "
        f"Falling back to hand-coded signs in DEFAULT_SPEC / spec_for_gender. "
        f"Run estimate_ordinary_dev.py to compute data-driven directions."
    )


def apply_direction_prior(spec, gender="all", force_sign=None, prior=None, prior_path=None,
                          warn=True):
    """Return a copy of spec with modes from the direction prior, then force_sign.

    If no prior is found, hand-coded modes are kept and a warning is printed once.
    """
    out = {k: dict(v) for k, v in spec.items()}
    rec = prior if prior is not None else load_direction_prior(gender, prior_path)
    used = None
    if rec:
        modes = rec.get("modes") or {}
        for k, mode in modes.items():
            if k in out and mode in ("pos", "neg", "signed"):
                out[k]["mode"] = mode
        used = rec.get("_path") or "in-memory"
    elif warn:
        warn_missing_prior(gender)
    force_sign = force_sign or {}
    for k, mode in force_sign.items():
        if k in out and mode in ("pos", "neg", "signed"):
            out[k]["mode"] = mode
            out[k]["forced"] = True
    return out, used
