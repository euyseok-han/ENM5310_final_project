"""3D-aware (yaw) support for the distortion pipeline (update10).

Idea: MediaPipe gives 478 landmarks with z (same pixel scale as x, more negative =
closer to the camera). We find the face's 3D symmetry plane, rotate the mesh about
the vertical axis so the face is frontal ("canonical"), run the unchanged update9
2D field there (all axes, grouped realism clip, tiers ...), and map that field back
to the image by a dense pull-back through a z-buffered depth map:

    q (image px) --depth--> 3D point --R--> canonical (x, y) --sample--> (dx, dy)
    image displacement = (R^T [dx, dy, 0])[:2] * visibility(q)

At yaw = 0, R = I and visibility = 1, so the field equals the update9 field exactly.
Visibility damps far-side surface that turns away from the camera (foreshortening /
occlusion) by the ratio of camera-facing cosines, image vs canonical.
"""
import cv2
import numpy as np

_FLIP = None


def flip_idx():
    global _FLIP
    if _FLIP is None:
        try:
            from train.flip_map import FLIP_IDX
        except Exception:  # package-relative fallback
            import importlib.util, os
            p = os.path.join(os.path.dirname(os.path.dirname(__file__)), "train", "flip_map.py")
            spec = importlib.util.spec_from_file_location("_flip_map", p)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            FLIP_IDX = m.FLIP_IDX
        _FLIP = np.asarray(FLIP_IDX, int)
    return _FLIP


def symmetry_frame(pts3):
    """Return dict(yaw_deg, R, c, n, resid) for (478,3) landmarks.

    Finds the improper orthogonal map S (a reflection) that best maps the mesh to
    its left/right-permuted self; its -1 eigenvector is the symmetry-plane normal n.
    R is the rotation about the image vertical axis that brings n into the x/y plane
    (yaw only; roll is removed by eye alignment and pitch is left as is so frontal
    behaviour does not change). Canonical point = R @ (p - c).
    yaw_deg > 0: the face's midline is turned toward image +x.
    """
    P = np.asarray(pts3, float)[:468]
    F = flip_idx()[:468]
    c = P.mean(0)
    A = P - c
    B = A[F]
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    S = Vt.T @ U.T
    if np.linalg.det(S) > 0:            # force a reflection
        Vt2 = Vt.copy(); Vt2[-1] *= -1
        S = Vt2.T @ U.T
    w, v = np.linalg.eig(S)
    k = int(np.argmin(np.real(w)))
    n = np.real(v[:, k]); n /= np.linalg.norm(n)
    if n[0] < 0:
        n = -n
    resid = float(np.sqrt(((A @ S.T - B) ** 2).sum(1).mean()))
    # yaw: angle of n in the x-z plane
    yaw = float(np.arctan2(n[2], n[0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    # rotation about y that maps (cos yaw, ., sin yaw) -> (1, ., 0)
    R = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    return dict(yaw_deg=float(np.degrees(yaw)), R=R, c=c, n=n, resid=resid)


def canonical_landmarks(pts3, frame):
    """(478,3) image-space landmarks -> (478,2) frontal canonical landmarks (pixel units,
    same origin as the image so R = I gives back the image landmarks exactly) and z."""
    P = np.asarray(pts3, float)
    Q = (P - frame["c"]) @ frame["R"].T + frame["c"]
    return Q[:, :2].astype(np.float64), Q[:, 2]


_TRI = None


def _triangles(L2):
    """Delaunay triangles over the frontal canonical 2D mesh (no fold-over there)."""
    sub = cv2.Subdiv2D((int(L2[:, 0].min()) - 10, int(L2[:, 1].min()) - 10,
                        int(np.ptp(L2[:, 0])) + 20, int(np.ptp(L2[:, 1])) + 20))
    pts = [tuple(map(float, p)) for p in L2[:468]]
    for p in pts:
        sub.insert(p)
    tri = sub.getTriangleList().reshape(-1, 3, 2)
    key = {(round(p[0], 3), round(p[1], 3)): i for i, p in enumerate(pts)}
    out = []
    for t in tri:
        ids = [key.get((round(float(x), 3), round(float(y), 3))) for x, y in t]
        if None not in ids:
            out.append(ids)
    T = np.array(out, int)
    # drop triangles across the open mouth / eyes is not needed for depth; keep all
    return T


def depth_and_normals(pts3, frame, size, G, canon_L2=None):
    """Z-buffered depth over the (G,G) grid (output px), camera-facing cosines in image
    and canonical frames, and a coverage mask. Uncovered cells get nearest-surface values."""
    P = np.asarray(pts3, float)
    h = size / G
    if canon_L2 is None:
        canon_L2, _ = canonical_landmarks(P, frame)
    T = _triangles(canon_L2)
    zbuf = np.full((G, G), np.inf)
    nimg = np.zeros((G, G, 3))
    gx = (np.arange(G) + 0.5) * h - 0.5
    # canonical (frontal) winding of every triangle; a triangle whose projected winding
    # flips in the image is back-facing / folded over at this yaw -> not visible.
    cw = np.sign((canon_L2[T[:, 1], 0] - canon_L2[T[:, 0], 0]) * (canon_L2[T[:, 2], 1] - canon_L2[T[:, 0], 1])
                 - (canon_L2[T[:, 1], 1] - canon_L2[T[:, 0], 1]) * (canon_L2[T[:, 2], 0] - canon_L2[T[:, 0], 0]))
    iw = ((P[T[:, 1], 0] - P[T[:, 0], 0]) * (P[T[:, 2], 1] - P[T[:, 0], 1])
          - (P[T[:, 1], 1] - P[T[:, 0], 1]) * (P[T[:, 2], 0] - P[T[:, 0], 0]))
    keep = (np.sign(iw) == cw) & (np.abs(iw) > 1e-3)
    for t in T[keep]:
        v = P[t]
        e1, e2 = v[1] - v[0], v[2] - v[0]
        nrm = np.cross(e1, e2)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        if nrm[2] > 0:            # orient toward camera (z negative = closer)
            nrm = -nrm
        x0, x1 = v[:, 0].min(), v[:, 0].max()
        y0, y1 = v[:, 1].min(), v[:, 1].max()
        i0 = max(int(np.floor((x0 + 0.5) / h - 0.5)), 0); i1 = min(int(np.ceil((x1 + 0.5) / h - 0.5)), G - 1)
        j0 = max(int(np.floor((y0 + 0.5) / h - 0.5)), 0); j1 = min(int(np.ceil((y1 + 0.5) / h - 0.5)), G - 1)
        if i1 < i0 or j1 < j0:
            continue
        X, Y = np.meshgrid(gx[i0:i1 + 1], gx[j0:j1 + 1])
        # barycentric in 2D projection
        d = (v[1, 1] - v[2, 1]) * (v[0, 0] - v[2, 0]) + (v[2, 0] - v[1, 0]) * (v[0, 1] - v[2, 1])
        if abs(d) < 1e-9:
            continue
        a = ((v[1, 1] - v[2, 1]) * (X - v[2, 0]) + (v[2, 0] - v[1, 0]) * (Y - v[2, 1])) / d
        b = ((v[2, 1] - v[0, 1]) * (X - v[2, 0]) + (v[0, 0] - v[2, 0]) * (Y - v[2, 1])) / d
        cc = 1 - a - b
        inside = (a >= -1e-6) & (b >= -1e-6) & (cc >= -1e-6)
        if not inside.any():
            continue
        z = a * v[0, 2] + b * v[1, 2] + cc * v[2, 2]
        sub = zbuf[j0:j1 + 1, i0:i1 + 1]
        upd = inside & (z < sub)
        sub[upd] = z[upd]
        nsub = nimg[j0:j1 + 1, i0:i1 + 1]
        nsub[upd] = nrm
    cover = np.isfinite(zbuf)
    if cover.sum() < 50:
        return None
    # despike: isolated cells much farther than their neighbourhood (residual overlap) -> drop
    zz = np.where(cover, zbuf, np.nan).astype(np.float32)
    zmed = cv2.medianBlur(np.nan_to_num(zz, nan=float(np.nanmedian(zz))).astype(np.float32), 5)
    spread = float(np.nanpercentile(zz, 95) - np.nanpercentile(zz, 5)) + 1e-6
    cover &= ~(np.abs(np.nan_to_num(zz, nan=0) - zmed) > 0.08 * spread)
    # smooth, hole-free depth: z-buffer only decides WHICH surface is visible; the depth we
    # pull back through must be smooth or its kinks become fold-overs in the flow.
    zc = np.where(cover, zbuf, 0.0).astype(np.float32)
    nc = np.where(cover[..., None], nimg, 0.0).astype(np.float32)
    m = cover.astype(np.float32)
    def nconv(a, s):
        num = cv2.GaussianBlur(a, (0, 0), s)
        den = cv2.GaussianBlur(m, (0, 0), s)
        if num.ndim == 3:
            den = den[..., None]
        return num / np.maximum(den, 1e-6), den
    s_in = max(1.5, 0.006 * size / h)          # light smoothing on the surface
    z_in, _ = nconv(zc, s_in)
    z_far, den_far = nconv(zc, 0.08 * G)       # wide fill for holes / hair / background
    # blend: inside surface use z_in, fade to the wide fill outside
    wcov = cv2.GaussianBlur(m, (0, 0), max(2.0, 0.015 * G))
    zfill = wcov * z_in + (1 - wcov) * z_far
    # flatten depth far from the face (background: no perspective structure to follow)
    zbg = float(np.median(zbuf[cover]))
    dist = cv2.distanceTransform((~cover).astype(np.uint8), cv2.DIST_L2, 5) / G
    fade = np.clip(1 - dist / 0.15, 0, 1)
    zfill = fade * zfill + (1 - fade) * zbg
    zfill = cv2.GaussianBlur(zfill.astype(np.float32), (0, 0), 1.0)
    n_in, _ = nconv(nc, max(1.0, 0.012 * size / h))
    n_far, _ = nconv(nc, 0.08 * G)
    nfill = wcov[..., None] * n_in + (1 - wcov[..., None]) * n_far
    nfill /= np.linalg.norm(nfill, axis=-1, keepdims=True) + 1e-9
    cos_img = np.clip(-nfill[..., 2], -1, 1)
    ncan = nfill @ frame["R"].T
    cos_can = np.clip(-ncan[..., 2], -1, 1)
    return dict(z=zfill, cover=cover, cos_img=cos_img, cos_can=cos_can)


def visibility(dn, lo=0.15, hi=0.75, a=0.3, blur_cells=4.0):
    """Far-side damping. Weight depends only on how much camera-facing was LOST by the
    yaw: q = (cos_img + a) / (cos_can + a). q >= hi -> 1 (so exactly 1 everywhere at yaw 0,
    including the frontal jaw silhouette), falling smoothly to 0 for surface that turned
    away (far cheek / ear side at large yaw)."""
    q = (dn["cos_img"] + a) / np.maximum(dn["cos_can"] + a, 1e-3)
    t = np.clip((q - lo) / (hi - lo), 0, 1)
    w = (t * t * (3 - 2 * t)).astype(np.float32)
    return cv2.GaussianBlur(w, (0, 0), blur_cells)


# contour landmark pairs (MediaPipe, left/right of the subject) used to measure each half's width
_CONTOUR_PAIRS = [(234, 454), (127, 356), (93, 323), (132, 361), (58, 288), (172, 397),
                  (136, 365), (150, 379), (21, 251), (54, 284), (103, 332), (67, 297)]
_MIDLINE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 17, 18, 200, 199, 175, 152]
FAR_YAW_ON = (1.0, 6.0)      # deg: foreshortening factor fades in between these |yaw| (0 at yaw 0)
FAR_RAMP = (0.02, 0.40)      # fraction of the far half-width over which the factor ramps 1 -> r
FAR_R_MIN = 0.08            # (applied to r before the gamma power)
FAR_RAMP_MIN_PX_FRAC = 0.12  # ramp length floor, as a fraction of the near half-width
FAR_GAMMA = 1.25            # 1.0 = equal relative change far/near; >1 = far side clearly less (never more)
FAR_RAMP_SHIFT = 0.25       # fraction of the ramp length that lies on the near side of the midline
FAR_HF_MIN = 0.08           # far half-width floor, as a fraction of the near half-width
FAR_BLUR_CELLS = 2.5        # smoothing of the factor, in grid cells


def _smooth01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def far_side_factor(pts3, frame, size, G):
    """v8.4y: horizontal-displacement factor (G,G) float32 in [FAR_R_MIN, 1] for the far
    (receding) half of a yawed face, plus info dict.

    The canonical field is rotated back with dx_img = dx_can * cos(yaw) on BOTH halves, but the
    far half is foreshortened in the image: its image half-width (midline -> contour) is much
    smaller than the near half's, so the same pixel push is a much larger RELATIVE change there.
    Fix: scale the image-x component on the far side by r(y)**FAR_GAMMA with r(y) = hw_far(y) /
    hw_near(y), measured from the contour landmarks (gamma 1 -> far_rel == near_rel; 1.25 -> a bit less). The factor is
    1 on the near side and at the midline (ramps in over FAR_RAMP of the far half-width, no seam)
    and is exactly 1 at yaw 0 (faded in between FAR_YAW_ON degrees)."""
    info = dict(r_mean=1.0, gain=0.0, far_sign=0, applied=False)
    yaw = abs(float(frame.get("yaw_deg", 0.0)))
    gain = float(_smooth01((yaw - FAR_YAW_ON[0]) / (FAR_YAW_ON[1] - FAR_YAW_ON[0])))
    info["gain"] = gain
    if gain <= 0.0 or pts3 is None:
        return None, info
    P = np.asarray(pts3, float)
    mid = P[_MIDLINE]
    a, b = np.polyfit(mid[:, 1], mid[:, 0], 1)
    ys, hl, hr = [], [], []
    for i, j in _CONTOUR_PAIRS:                  # i = image-left landmark, j = image-right landmark
        m_i, m_j = a * P[i, 1] + b, a * P[j, 1] + b
        ys.append(0.5 * (P[i, 1] + P[j, 1]))
        hl.append(m_i - P[i, 0])                 # SIGNED: <= 0 once the far contour has turned behind the midline
        hr.append(P[j, 0] - m_j)
    ys, hl, hr = np.array(ys), np.array(hl), np.array(hr)
    far_sign = -1.0 if np.mean(hl) < np.mean(hr) else 1.0       # -1: image-left half is the far half
    hf_s, hn_s = (hl, hr) if far_sign < 0 else (hr, hl)
    keep = hn_s > 4.0
    if keep.sum() < 5:
        return None, info
    o = np.argsort(ys[keep])
    ys, hn_s, hf_s = ys[keep][o], hn_s[keep][o], hf_s[keep][o]

    def _smooth_interp(yq, yy, vv):
        v = np.convolve(np.pad(vv, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        return np.interp(yq, yy, v)

    h = size / G
    gx = (np.arange(G) + 0.5) * h - 0.5
    X, Y = np.meshgrid(gx, gx)
    hn_y = np.maximum(_smooth_interp(gx, ys, hn_s), 8.0)
    hf_y = np.clip(_smooth_interp(gx, ys, hf_s), FAR_HF_MIN * hn_y, hn_y)   # far half never wider than near
    r_y = np.clip(hf_y / hn_y, FAR_R_MIN, 1.0) ** FAR_GAMMA      # gamma > 1: a little LESS than equal relative change
    r_y = 1.0 - gain * (1.0 - r_y)
    mx = (a * gx + b)[:, None]                                  # midline x per image row
    s = far_sign * (X - mx)                                     # >0 on the far side
    # ramp 1 -> r over a length Lr = max(0.38*hf, FAR_RAMP_MIN_PX_FRAC*hn) px, starting FAR_RAMP_SHIFT*Lr before the midline
    # (the absolute floor keeps the slope gentle when the far half is only a sliver, i.e. at ~45 deg)
    Lr = np.maximum((FAR_RAMP[1] - FAR_RAMP[0]) * hf_y, FAR_RAMP_MIN_PX_FRAC * hn_y)[:, None]
    s0 = FAR_RAMP[0] * hf_y[:, None] - FAR_RAMP_SHIFT * Lr      # ramp starts slightly on the near side of the midline
    ramp = _smooth01((s - s0) / np.maximum(Lr, 1.0))
    fac = 1.0 - (1.0 - r_y[:, None]) * ramp
    fac = cv2.GaussianBlur(fac.astype(np.float32), (0, 0), FAR_BLUR_CELLS)
    info.update(r_mean=float(np.mean(r_y)), far_sign=int(far_sign), applied=True)
    return fac.astype(np.float32), info


def pullback_field(d_canon, frame, dn, size, damp=True, far_mode="v84", pts3=None):
    """Map a canonical-frame field (G,G,2) to the image grid. See module docstring.
    far_mode 'v84': update10 behaviour. 'foreshorten' (v8.4y): the image-x component on the far
    half is additionally scaled by far_side_factor(); identical to 'v84' at yaw 0."""
    G = d_canon.shape[0]
    h = size / G
    gx = (np.arange(G) + 0.5) * h - 0.5
    X, Y = np.meshgrid(gx, gx)
    P = np.stack([X, Y, dn["z"]], -1)
    Q = (P - frame["c"]) @ frame["R"].T + frame["c"]
    mx = ((Q[..., 0] + 0.5) / h - 0.5).astype(np.float32)
    my = ((Q[..., 1] + 0.5) / h - 0.5).astype(np.float32)
    dc = cv2.remap(d_canon.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    d3 = np.concatenate([dc, np.zeros_like(dc[..., :1])], -1)
    di = (d3 @ frame["R"])[..., :2]        # R^T applied to row vectors
    if far_mode == "foreshorten":
        fac, _ = far_side_factor(pts3, frame, size, G)
        if fac is not None:
            fx = fac if not damp else np.minimum(fac, visibility(dn))   # same cause: do not double count
            di[..., 0] = di[..., 0] * fx
            if damp:
                di[..., 1] = di[..., 1] * visibility(dn)
            return di.astype(np.float32)
    if damp:
        di = di * visibility(dn)[..., None]
    return di.astype(np.float32)
