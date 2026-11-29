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

from .landmarks import GROUPS, IDX, forehead_points

# name: probability p, gaussian sigma, mode ('signed' | 'pos' | 'neg'); values clipped at ±2σ.
# Distances are fractions of face width fw; scale changes are relative (0.10 = 10%).
#  +y is down, +x is to the viewer's right (subject's left).
DEFAULT_SPEC = {
    # --- eyes ---
    "eye_asym_shift":  dict(p=0.18, sigma=0.018, mode="signed"),  # one eye up/down
    "eye_asym_scale":  dict(p=0.15, sigma=0.075, mode="signed"),  # one eye size
    "eye_distance":    dict(p=0.22, sigma=0.032, mode="pos"),     # 미간 넓힘 only
    "eye_size":        dict(p=0.20, sigma=0.090, mode="neg"),     # both eyes smaller
    "eye_tilt":        dict(p=0.75, sigma=0.028, mode="pos"),     # outer corners droop (fw)
    "eye_tilt_asym":   dict(p=0.18, sigma=0.018, mode="pos"),     # extra droop on ONE eye
    "brow_eye_gap":    dict(p=0.18, sigma=0.020, mode="signed"),  # + = brows up (larger gap)
    # --- nose / midface / mouth ---
    "nostril_width":   dict(p=0.75, sigma=0.130, mode="pos"),     # 콧볼/콧구멍 확대
    "nose_length":     dict(p=0.72, sigma=0.030, mode="pos"),     # 코 길어짐 (tip down)
    "nose_tip_width":  dict(p=0.18, sigma=0.160, mode="pos"),     # 코끝 넓어짐
    "nose_deviate":    dict(p=0.18, sigma=0.026, mode="pos"),     # 콧대 휨 (side 랜덤)
    "midface_length":  dict(p=0.22, sigma=0.028, mode="pos"),     # 눈–입 중안부 길어짐
    "philtrum_length": dict(p=0.75, sigma=0.022, mode="pos"),     # 인중 길어짐
    "mouth_width":     dict(p=0.20, sigma=0.110, mode="neg"),     # 입 좁아짐
    "lips_thin":       dict(p=0.18, sigma=0.180, mode="pos"),     # 입술 얇아짐 (vertical shrink)
    # --- jaw / cheeks / forehead / asymmetry ---
    "jaw_width":       dict(p=0.75, sigma=0.045, mode="pos"),     # 턱 넓어짐
    "chin_length":     dict(p=0.18, sigma=0.032, mode="signed"),  # 긴 턱(+) / 짧은·무턱(-)
    "cheek_width":     dict(p=0.20, sigma=0.028, mode="pos"),     # 광대 넓어짐
    "face_asymmetry":  dict(p=0.22, sigma=0.028, mode="pos"),     # 한쪽 광대·턱선 + 입꼬리 처짐
    "forehead_height": dict(p=0.18, sigma=0.052, mode="pos"),     # 이마 높아짐
    "forehead_width":  dict(p=0.15, sigma=0.032, mode="pos"),     # 이마 넓어짐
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
SEVERITY = {"low": 0.55, "mild": 0.55, "medium": 1.0, "high": 1.35}


def parse_severity(s):
    """'low'|'mild'|'medium'|'high'|'mixed'|float -> callable(rng)->multiplier."""
    if isinstance(s, str) and s == "mixed":
        return lambda rng: float(rng.uniform(0.65, 1.40))
    v = SEVERITY[s] if isinstance(s, str) and s in SEVERITY else float(s)
    return lambda rng: v


def sample_params(rng, spec=None, severity=1.0, p_scale=1.0, clip=2.0,
                  min_active=2, max_active=6):
    """Choose which distortions are active and sample clipped-gaussian amounts.

    First sample how many types to apply (typically 3–5, min_active..max_active),
    then pick that many types without replacement with weights proportional to
    each type's `p` (so 'important' types with higher p appear more often).
    """
    spec = spec or DEFAULT_SPEC
    P = {k: 0.0 for k in spec}
    P["eye_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["eye_tilt_side"] = "right" if rng.random() < 0.5 else "left"
    P["face_asym_side"] = "right" if rng.random() < 0.5 else "left"
    P["nose_deviate_side"] = "right" if rng.random() < 0.5 else "left"
    keys = list(spec)
    # discrete n: 2..6, peaked at 4 (E[n]≈4.0)
    n_lo, n_hi = int(min_active), int(max(min_active, max_active))
    n_hi = min(n_hi, len(keys))
    support = list(range(n_lo, n_hi + 1))
    # default weights if the range is the usual 2–6; otherwise uniform-ish peaked at mid
    default_w = {2: 0.10, 3: 0.24, 4: 0.36, 5: 0.22, 6: 0.08}
    w = np.array([default_w.get(n, 1.0) for n in support], float)
    w = w / w.sum()
    n_active = int(rng.choice(support, p=w))
    weights = np.array([max(spec[k]["p"] * p_scale, 1e-6) for k in keys], float)
    weights = weights / weights.sum()
    # weighted sample without replacement
    chosen, avail, aw = [], list(range(len(keys))), weights.copy()
    for _ in range(n_active):
        aw = aw / aw.sum()
        i = int(rng.choice(len(avail), p=aw))
        chosen.append(avail.pop(i))
        aw = np.delete(aw, i)
    active = [keys[i] for i in chosen]
    for k in active:
        s = spec[k]
        z = float(np.clip(rng.normal(), -clip, clip))
        z = abs(z) if s["mode"] == "pos" else (-abs(z) if s["mode"] == "neg" else z)
        P[k] = round(z * s["sigma"] * severity, 5)
    P["active"] = active
    P["severity"] = round(float(severity), 4)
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

    # ----- eyes: distance, size, vertical asymmetry -----
    for side in ("right", "left"):
        c, ew = g["eye_c"][side], g["eye_w"][side]
        out = -1.0 if side == "right" else 1.0
        if _p(P, "eye_distance"):
            _translate(d, X, Y, c, (out * P["eye_distance"] * fw / 2, 0.0), 0.8 * ew, 0.7 * ew)
        if _p(P, "eye_asym_shift") and P.get("eye_asym_side", "left") == side:
            _translate(d, X, Y, c, (0.0, P["eye_asym_shift"] * fw), 0.7 * ew, 0.6 * ew)
        sc = _p(P, "eye_size") + (_p(P, "eye_asym_scale") if P.get("eye_asym_side", "left") == side else 0.0)
        if sc:
            _scale_about(d, X, Y, c, 0.6 * sc, sc, 0.7 * ew, 0.7 * ew)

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

    # ----- nose: length, alar width, tip width, deviation -----
    nw = g["nose_w"]
    if _p(P, "nostril_width"):
        _scale_about(d, X, Y, g["nose_c"], P["nostril_width"], 0.3 * P["nostril_width"],
                     0.65 * nw, 0.45 * nw)
    if _p(P, "nose_length"):
        _translate(d, X, Y, g["nose_c"], (0.0, P["nose_length"] * fw), 0.55 * nw, 0.60 * nw)
    if _p(P, "nose_tip_width"):
        _scale_about(d, X, Y, g["nose_tip"], P["nose_tip_width"], 0.15 * P["nose_tip_width"],
                     0.38 * nw, 0.32 * nw)
    if _p(P, "nose_deviate"):
        _apply_nose_deviate(d, X, Y, g, P["nose_deviate"] * fw,
                            P.get("nose_deviate_side", "left"))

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
    if any(_p(P, k) for k in ("jaw_width", "chin_length", "cheek_width", "face_asymmetry")):
        _apply_lower_face(d, X, Y, g,
                          jaw=_p(P, "jaw_width"), chin=_p(P, "chin_length"),
                          cheek=_p(P, "cheek_width"), asym=_p(P, "face_asymmetry"),
                          asym_side=P.get("face_asym_side", "left"))

    # ----- forehead -----
    if _p(P, "forehead_height") or _p(P, "forehead_width"):
        H = forehead_points(L, fh_factor)
        pts, vecs = list(H), []
        for p in H:
            lat = np.clip((abs(p[0] - cx) / (fw / 2) - 0.35) / 0.5, 0, 1)
            vecs.append([np.sign(p[0] - cx) * _p(P, "forehead_width") * fw * lat,
                         -_p(P, "forehead_height") * fw * (1.0 - 0.35 * lat)])
        for i in GROUPS["right_brow"] + GROUPS["left_brow"] + [33, 263, 133, 362]:
            pts.append(L[i]); vecs.append([0.0, 0.0])
        _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.13 * fw, w0=0.2)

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
    """Bend the nasal bridge toward `side` (subject's right/left), more at the tip than the root."""
    L, fw = g["L"], g["fw"]
    sgn = -1.0 if side == "right" else 1.0          # subject's right = image left = -x
    # weights along the bridge, root → tip
    wts = {168: 0.05, 6: 0.15, 197: 0.40, 195: 0.65, 5: 0.85, 4: 1.00, 1: 1.00}
    pts, vecs = [], []
    for i, w in wts.items():
        pts.append(L[i]); vecs.append([sgn * amp_px * w, 0.15 * amp_px * w])  # slight tip-down too
    # alae follow partially so the nose moves as a unit, not just the ridge
    for i in GROUPS["right_ala"] + GROUPS["left_ala"]:
        pts.append(L[i]); vecs.append([sgn * amp_px * 0.35, 0.0])
    for i in [IDX["GLABELLA"], 9, 8, IDX["LIP_UP"], IDX["SUBNASALE"]]:
        pts.append(L[i]); vecs.append([0.0, 0.0])
    _kernel_reg(d, X, Y, np.array(pts), np.array(vecs), 0.10 * fw, w0=0.18)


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
