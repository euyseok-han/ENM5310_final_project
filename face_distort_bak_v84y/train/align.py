"""Face alignment for inference, reusing the generator's MediaPipe + eye-based crop.

Inference-only: when the aligned square would leave the original frame we (1) shift
and modestly zoom so more of the square stays in-frame, (2) fill the rest with a
blurred edge-replicate (never BORDER_REFLECT, which mirrored the face into the
model input), and (3) paste back only a feathered face-region mask, premultiplied,
so the crop square itself never appears as a seam. Dataset generation is untouched.
"""
import cv2
import numpy as np

from fdlib.landmarks import FaceMesh, alignment_matrix, yaw_ratio, IDX, GROUPS, forehead_points


def _warp_valid(src_hw, M, size):
    """Float mask in [0, 1]: 1 where the crop samples a real in-frame pixel of the source."""
    ones = np.full(src_hw, 255, np.uint8)
    inside = cv2.warpAffine(ones, np.asarray(M, np.float64), (size, size),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.clip(inside.astype(np.float32) / 255.0, 0.0, 1.0)


def _edge_bands(valid, thresh=0.5):
    """How many crop pixels on each side are (almost) fully out of frame."""
    col = (valid >= thresh).mean(0)
    row = (valid >= thresh).mean(1)
    size = valid.shape[0]

    def run(v):
        n = 0
        while n < len(v) and v[n] < 1e-3:
            n += 1
        return n

    return dict(left=run(col), right=run(col[::-1]), top=run(row), bottom=run(row[::-1]))


def _inframe_adjust(M, img_hw, size, max_eye_shift=0.10, max_zoom=1.08):
    """Translate, then modestly zoom about the eye midpoint, to reduce out-of-frame padding.

    Eyes may move by at most `max_eye_shift` of the crop, and scale by at most `max_zoom`,
    so the model still sees a crop close to the training alignment. Remainder is padded.
    """
    h, w = img_hw
    M = np.asarray(M, np.float64).copy()
    max_s = max_eye_shift * size

    def bands(M):
        return _edge_bands(_warp_valid((h, w), M, size))

    b = bands(M)
    dx = float(np.clip((b["right"] - b["left"]) / 2.0, -max_s, max_s))
    dy = float(np.clip((b["bottom"] - b["top"]) / 2.0, -max_s, max_s))
    # only shift a side if the opposite side has slack (don't push a new side out)
    if b["left"] > 0 and b["right"] == 0:
        dx = -min(b["left"], max_s)
    elif b["right"] > 0 and b["left"] == 0:
        dx = min(b["right"], max_s)
    if b["top"] > 0 and b["bottom"] == 0:
        dy = -min(b["top"], max_s)
    elif b["bottom"] > 0 and b["top"] == 0:
        dy = min(b["bottom"], max_s)
    M[0, 2] += dx
    M[1, 2] += dy

    b = bands(M)
    cx, cy = 0.5 * size, 0.40 * size

    def z_for(oob, center, toward_zero):
        if oob <= 0:
            return 1.0
        if toward_zero:
            # left/top: map boundary at `oob` to 0: center + (oob - center)*z = 0
            if oob >= center:
                return max_zoom
            return center / (center - oob)
        # right/bottom: map boundary at (size-1-oob) to size-1
        room = (size - 1) - center
        if oob >= room:
            return max_zoom
        return room / (room - oob)

    z = max(z_for(b["left"], cx, True), z_for(b["right"], cx, False),
            z_for(b["top"], cy, True), z_for(b["bottom"], cy, False), 1.0)
    z = min(float(z), max_zoom)
    if z > 1.001:
        S = np.array([[z, 0.0, cx * (1.0 - z)],
                      [0.0, z, cy * (1.0 - z)],
                      [0.0, 0.0, 1.0]], np.float64)
        M = (S @ np.vstack([M, [0.0, 0.0, 1.0]]))[:2]
    return M


def _pad_fill(src, Mw, size):
    """Warp `src` with Mw into a size x size crop.

    In-frame pixels are sampled normally (cubic). Out-of-frame pixels are a blurred
    edge-replicate mixed toward neutral grey — never a reflected copy of the face.
    Returns (crop_bgr uint8, valid float32 HxW in [0,1]).
    """
    crop_rep = cv2.warpAffine(src, Mw, (size, size), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    valid = _warp_valid(src.shape[:2], Mw, size)
    sigma = max(8.0, 0.07 * size)
    blur = cv2.GaussianBlur(crop_rep, (0, 0), sigma)
    grey = np.full_like(crop_rep, 128)
    fill = cv2.addWeighted(blur, 0.55, grey, 0.45, 0)
    vf = valid[..., None]
    crop = (crop_rep.astype(np.float32) * vf + fill.astype(np.float32) * (1.0 - vf))
    return np.clip(crop, 0, 255).astype(np.uint8), valid


def face_blend_mask(lm, size, valid=None, blur_frac=0.10, dilate_frac=0.08):
    """Soft face-shaped mask in crop space (oval + hairline, dilated, feathered).

    Used so paste-back writes the face, not the whole aligned square (which is what
    produced a hard rectangular seam on shoulders / background).
    """
    if lm is None:
        m = np.ones((size, size), np.float32)
        inset = int(0.08 * size)
        m[:inset] = 0
        m[-inset:] = 0
        m[:, :inset] = 0
        m[:, -inset:] = 0
        m = cv2.GaussianBlur(m, (0, 0), max(4.0, 0.05 * size))
    else:
        L = np.asarray(lm, np.float64)
        pts = [L[GROUPS["face_oval"]]]
        try:
            pts.append(forehead_points(L, 0.5))
        except Exception:
            pass
        P = np.concatenate(pts, 0).astype(np.float32)
        canvas = np.zeros((size, size), np.uint8)
        hull = cv2.convexHull(np.round(P).astype(np.int32))
        cv2.fillConvexPoly(canvas, hull, 255)
        fw = float(abs(L[IDX["L_EAR"], 0] - L[IDX["R_EAR"], 0]))
        k = int(max(3, dilate_frac * max(fw, 1.0))) | 1
        canvas = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = cv2.GaussianBlur(canvas, (0, 0), max(4.0, blur_frac * max(fw, 1.0))).astype(np.float32) / 255.0
    if valid is not None:
        v = np.asarray(valid, np.float32)
        if v.max() > 1.0:
            v = v / 255.0
        # keep the valid/invalid boundary soft, but never paste a fully out-of-frame pixel
        vsoft = cv2.GaussianBlur(v, (0, 0), max(2.0, 0.02 * size))
        m = m * np.clip(vsoft, 0.0, 1.0)
    return np.clip(m, 0.0, 1.0)


def flow_validity_weight(valid, size=None, erode=5, blur=4.0):
    """Weight in [0,1] that is 0 on (and just inside) out-of-frame pixels.

    Multiply the predicted flow by this so the warp does not sample the padded fill
    or invent motion across the frame edge.
    """
    v = np.asarray(valid, np.float32)
    if v.max() > 1.0:
        v = v / 255.0
    hard = (v >= 0.5).astype(np.uint8)
    if erode and erode > 0:
        k = int(erode) | 1
        hard = cv2.erode(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    w = hard.astype(np.float32)
    if blur and blur > 0:
        w = cv2.GaussianBlur(w, (0, 0), float(blur))
    return np.clip(w, 0.0, 1.0)


def grey_invalid(img, valid, grey=128):
    """Replace out-of-frame (padded) pixels with a neutral grey for display."""
    v = np.asarray(valid, np.float32)
    if v.max() > 1.0:
        v = v / 255.0
    v = np.clip(v, 0.0, 1.0)[..., None]
    out = img.astype(np.float32) * v + float(grey) * (1.0 - v)
    return np.clip(out, 0, 255).astype(np.uint8)




def face_pad_fraction(valid, lm, size=None):
    """Fraction of the face (jaw-weighted) that was sampled from outside the frame.

    0 when the whole face hull is in-frame. Used to shrink --adapt on edge crops:
    a few hair pixels out of frame should barely count; grey pad next to the jaw
    should count a lot.
    """
    if valid is None:
        return 0.0
    v = np.asarray(valid, np.float32)
    if v.max() > 1.0:
        v = v / 255.0
    v = np.clip(v, 0.0, 1.0)
    size = int(size or v.shape[0])
    if lm is None:
        return float(1.0 - v.mean())
    w = face_blend_mask(lm, size, valid=None, blur_frac=0.08, dilate_frac=0.10)
    # extra weight on the lower face (mouth / jaw / chin), where a missing edge
    # most biases chin-length and jaw-width measurements.
    mouth_y = float(np.mean([lm[IDX["MOUTH_L"], 1], lm[IDX["MOUTH_R"], 1], lm[IDX["CHIN"], 1]]))
    yy = np.arange(size, dtype=np.float32)[:, None]
    jaw = np.clip(0.45 + 1.2 * (yy - mouth_y) / max(0.28 * size, 1.0), 0.45, 1.8)
    w = np.clip(w, 0.0, 1.0) * jaw
    denom = float(w.sum())
    if denom < 1e-6:
        return float(1.0 - v.mean())
    return float(((1.0 - v) * w).sum() / denom)

def align_image(bgr, mesh, size, eye_dist=0.25, eye_y=0.40, max_yaw=1.0, max_pad=0.4,
                inframe_adjust=True):
    """Align a BGR image to a `size` x `size` crop.

    Returns dict(crop, lm, M, yaw, pad, orig, valid, scale) where M (2x3) maps
    ORIGINAL image pixels to the crop (so inverse-warp pastes the result back)
    and `valid` is a float32 HxW mask (1 = sampled from the original frame).
    On failure returns a reason string.
    """
    faces = mesh.detect(bgr)
    if len(faces) == 0:
        return "no_face"
    if len(faces) > 1:
        def span(lm):
            return float(np.linalg.norm(lm[473] - lm[468]))
        lm = max(faces, key=span)
    else:
        lm = faces[0]
    yaw = yaw_ratio(lm)
    if abs(yaw) > max_yaw:
        return "non_frontal"
    M, s = alignment_matrix(lm, size, eye_dist, eye_y)
    if inframe_adjust:
        M = _inframe_adjust(M, bgr.shape[:2], size)
    # pre-shrink with INTER_AREA when strongly downscaling, then one affine warp
    f = min(1.0, 2.0 * s)
    src = bgr if f >= 1.0 else cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    M3 = np.vstack([np.asarray(M, np.float64), [0.0, 0.0, 1.0]])
    if f < 1.0:
        Mw = (M3 @ np.linalg.inv(np.diag([f, f, 1.0])))[:2]
    else:
        Mw = M3[:2]
    crop, valid = _pad_fill(src, Mw, size)
    pad = float(1.0 - valid.mean())
    if pad > max_pad:
        return "too_much_padding"
    faces2 = mesh.detect(crop)
    lm2 = faces2[0] if len(faces2) == 1 else None
    yaw_deg, pts3 = None, None
    if hasattr(mesh, "detect3d"):
        try:
            from fdlib import pose3d as _p3
            f3 = mesh.detect3d(crop)
            if f3:
                rec = f3[0] if len(f3) == 1 else max(
                    f3, key=lambda f: float(np.ptp(f["pts"][:, 0]) * np.ptp(f["pts"][:, 1])))
                pts3 = rec["pts"]
                yaw_deg = float(_p3.symmetry_frame(pts3)["yaw_deg"])
                if lm2 is None:
                    lm2 = pts3[:, :2].copy()
        except Exception:
            yaw_deg, pts3 = None, None
    return dict(crop=crop, lm=lm2, M=np.asarray(M, np.float64), yaw=yaw, pad=pad,
                orig=bgr, scale=s, valid=valid, yaw_deg=yaw_deg, pts3=pts3)


def paste_back(crop_bgr, orig_bgr, M, feather=0.04, valid=None, lm=None, feather_px=None):
    """Paste an aligned crop back into the original image with a soft face-shaped edge.

    Only pixels that come from the original frame (see `valid`) and that lie in a
    feathered face hull are written. The blend is premultiplied and feathered in
    *crop* space, then warped, so a hard rectangular seam cannot appear — including
    the halo you get from blurring a hard square mask after warping it into a
    zero-border canvas.

    `feather` is kept for call compatibility (it is interpreted as a fraction of
    crop size when `feather_px` is not given).
    """
    h, w = orig_bgr.shape[:2]
    size = crop_bgr.shape[0]
    sig = float(feather_px) if feather_px is not None else max(6.0, float(feather) * size * 1.5)
    alpha = face_blend_mask(lm, size, valid=valid, blur_frac=max(0.08, sig / max(size, 1)))
    # one more light blur so the face-hull edge is gradual at any resolution
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(3.0, sig * 0.5))
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)

    M3 = np.vstack([np.asarray(M, np.float64), [0.0, 0.0, 1.0]])
    Minv = np.linalg.inv(M3)[:2]
    premul = crop_bgr.astype(np.float32) * alpha[..., None]
    warped_c = cv2.warpAffine(premul, Minv, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_a = cv2.warpAffine(alpha, Minv, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_a = np.clip(warped_a, 0.0, 1.0)[..., None]
    out = orig_bgr.astype(np.float32) * (1.0 - warped_a) + warped_c
    return np.clip(out, 0, 255).astype(np.uint8)
