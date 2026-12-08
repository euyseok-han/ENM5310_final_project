"""Unicode-path-safe image read/write for Windows (cv2.imread/imwrite break on non-ASCII paths)."""
from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """Read an image from `path` (str or Path), including Korean / non-ASCII names.

    Always returns a 3-channel BGR uint8 image, or None. A PNG alpha channel is
    composited over white (then dropped), so transparent screenshots don't become
    a 4-channel array that later steps reject.
    """
    path = Path(path)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, FileNotFoundError):
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        if flags != cv2.IMREAD_GRAYSCALE:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img
    if img.shape[2] == 4:
        b, g, r, a = cv2.split(img)
        alpha = a.astype(np.float32) / 255.0
        bg = 255.0
        b = b.astype(np.float32) * alpha + bg * (1.0 - alpha)
        g = g.astype(np.float32) * alpha + bg * (1.0 - alpha)
        r = r.astype(np.float32) * alpha + bg * (1.0 - alpha)
        img = cv2.merge([b, g, r]).clip(0, 255).astype(np.uint8)
    return img


def imwrite(path, img, params=None):
    """Write `img` to `path` (str or Path). Returns True on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    if ext.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        ext = ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True
