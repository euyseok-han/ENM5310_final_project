"""Option B: mild random degradations applied to the INPUT x only (independent of the geometric
distortion, also on identity pairs) so that softness/noise/JPEG artefacts are not a cue."""
import cv2
import numpy as np


def sample_degradation(rng, strength=1.0):
    d = {}
    if rng.random() < 0.5:
        d["blur_sigma"] = round(float(rng.uniform(0.3, 1.3)) * strength, 3)
    if rng.random() < 0.25:
        d["sharpen_amount"] = round(float(rng.uniform(0.3, 1.0)) * strength, 3)
    if rng.random() < 0.30:
        d["noise_sigma"] = round(float(rng.uniform(1.0, 4.0)) * strength, 3)
    if rng.random() < 0.40:
        d["jpeg_quality"] = int(np.clip(round(rng.uniform(55, 95) + (1 - strength) * 20), 30, 98))
    return d


def apply_degradation(img, d, rng):
    out = img
    if "blur_sigma" in d:
        out = cv2.GaussianBlur(out, (0, 0), d["blur_sigma"])
    if "sharpen_amount" in d:
        bl = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1 + d["sharpen_amount"], bl, -d["sharpen_amount"], 0)
    if "noise_sigma" in d:
        n = rng.normal(0, d["noise_sigma"], out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if "jpeg_quality" in d:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, d["jpeg_quality"]])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out
