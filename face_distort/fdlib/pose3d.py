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


def pullback_field(d_canon, frame, dn, size, damp=True):
    """Map a canonical-frame field (G,G,2) to the image grid. See module docstring."""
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
    if damp:
        di = di * visibility(dn)[..., None]
    return di.astype(np.float32)
