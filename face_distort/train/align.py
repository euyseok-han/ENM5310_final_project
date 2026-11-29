"""Face alignment for inference, reusing the generator's MediaPipe + eye-based crop."""
import cv2
import numpy as np

from fdlib.landmarks import FaceMesh, alignment_matrix, yaw_ratio


def align_image(bgr, mesh, size, eye_dist=0.25, eye_y=0.40, max_yaw=1.0, max_pad=0.4):
    """Align a BGR image to a `size` x `size` crop.

    Returns dict(crop, lm, M, yaw, pad, orig) where M (2x3) maps ORIGINAL image
    pixels to the crop (so inverse-warp pastes the result back). On failure
    returns a reason string.
    """
    faces = mesh.detect(bgr)
    if len(faces) == 0:
        return "no_face"
    if len(faces) > 1:
        # pick the largest (by eye distance) rather than refusing at infer time
        def span(lm):
            return float(np.linalg.norm(lm[473] - lm[468]))
        lm = max(faces, key=span)
    else:
        lm = faces[0]
    yaw = yaw_ratio(lm)
    if abs(yaw) > max_yaw:
        return "non_frontal"
    M, s = alignment_matrix(lm, size, eye_dist, eye_y)
    f = min(1.0, 2.0 * s)
    src = bgr if f >= 1.0 else cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    M3 = np.vstack([M, [0, 0, 1]])
    if f < 1.0:
        M3 = M3 @ np.linalg.inv(np.diag([f, f, 1.0]))
    Mw = M3[:2]
    crop = cv2.warpAffine(src, Mw, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    # Mw maps `src` -> crop; src may be a downscaled copy of bgr
    if f < 1.0:
        M_orig = (np.vstack([Mw, [0, 0, 1]]) @ np.diag([f, f, 1.0]))[:2]
    else:
        M_orig = Mw
    ones = np.full(src.shape[:2], 255, np.uint8)
    inside = cv2.warpAffine(ones, Mw, (size, size), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pad = float(1.0 - (inside > 0).mean())
    if pad > max_pad:
        return "too_much_padding"
    faces2 = mesh.detect(crop)
    lm2 = faces2[0] if len(faces2) == 1 else None
    return dict(crop=crop, lm=lm2, M=M_orig, yaw=yaw, pad=pad, orig=bgr, scale=s)


def paste_back(crop_bgr, orig_bgr, M, feather=0.04):
    """Paste an aligned crop back into the original image with a soft edge."""
    h, w = orig_bgr.shape[:2]
    M3 = np.vstack([np.asarray(M, np.float64), [0, 0, 1]])
    Minv = np.linalg.inv(M3)[:2]
    warped = cv2.warpAffine(crop_bgr, Minv, (w, h), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = np.full(crop_bgr.shape[:2], 255, np.uint8)
    mask = cv2.warpAffine(mask, Minv, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sigma = max(1.0, feather * min(h, w))
    soft = cv2.GaussianBlur(mask, (0, 0), sigma).astype(np.float32) / 255.0
    # don't bleed outside the original (near-zero mask stays orig)
    alpha = soft[..., None]
    out = orig_bgr.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
