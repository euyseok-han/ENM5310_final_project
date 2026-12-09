"""--full-res path of train/infer.py.  python tests/test_infer_fullres.py

Math tests use a hand-made similarity M (no MediaPipe needed). A real-face test runs
too when an image is found (env FACE_IMG, or any image in infer_input*/ next to the repo)
and MediaPipe works; otherwise it is skipped.
"""
import os, sys, glob
import numpy as np
import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from train.infer import fullres_warp, fullres_alpha
from train.warp import warp
from train.align import paste_back, face_blend_mask

S = 256


def textured(h=1500, w=1100, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        n = rng.random((h // 25 + 2, w // 25 + 2)).astype(np.float32)
        img[..., c] = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * 255
    for _ in range(60):  # edges / lines
        p1 = tuple(int(v) for v in rng.integers(0, [w, h]))
        p2 = tuple(int(v) for v in rng.integers(0, [w, h]))
        cv2.line(img, p1, p2, tuple(int(v) for v in rng.integers(0, 255, 3)), 3, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8)


def sim_M(scale, deg, center_orig, center_crop=(S / 2, S / 2)):
    a = np.deg2rad(deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = np.asarray(center_crop) - A @ np.asarray(center_orig)
    return np.hstack([A, t[:, None]])


def bump_flow(amp=7.0):
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    g = np.exp(-(((xs - 120) / 45) ** 2 + ((ys - 150) / 55) ** 2))
    return np.stack([amp * g, -0.6 * amp * g * np.cos(xs / 40)], 0).astype(np.float32)


def crop_of(img, M):
    return cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)


def ref_warp(crop, flow):
    x = torch.from_numpy(crop[..., ::-1].copy()).permute(2, 0, 1).float().div(255)[None]
    y = warp(x, torch.from_numpy(flow)[None])
    return (y[0].permute(1, 2, 0).numpy()[..., ::-1] * 255).clip(0, 255)


def test_zero_flow_identity():
    img = textured()
    M = sim_M(0.23, 12, (550, 700))
    out = fullres_warp(img, np.zeros((2, S, S), np.float32), M, np.ones((S, S), np.float32))
    assert out.shape == img.shape
    assert int(np.abs(out.astype(int) - img.astype(int)).max()) <= 1


def test_zero_alpha_identity_and_outside_unchanged():
    img = textured()
    M = sim_M(0.23, 12, (550, 700))
    out = fullres_warp(img, bump_flow(), M, np.zeros((S, S), np.float32))
    assert np.array_equal(out, img)
    # nonzero alpha only inside a small disc: pixels far outside the disc stay identical
    a = np.zeros((S, S), np.float32)
    cv2.circle(a, (120, 150), 60, 1.0, -1)
    a = cv2.GaussianBlur(a, (0, 0), 6)
    out = fullres_warp(img, bump_flow(), M, a)
    diff = np.abs(out.astype(int) - img.astype(int)).sum(-1)
    assert diff.max() > 30
    ys, xs = np.nonzero(diff)
    Mi = np.vstack([M, [0, 0, 1]])
    c = (M[:, :2] @ np.stack([xs, ys], 0) + M[:, 2:3])       # crop coords of changed px
    r = np.hypot(c[0] - 120, c[1] - 150)
    assert r.max() < 60 + 6 * 3.5, r.max()


def _farneback(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 21, 5, 7, 1.5, 0)


def test_geometry_matches_crop_warp():
    """Downscaling the full-res result into the crop reproduces warp(crop, flow)."""
    for scale, deg in [(0.23, 12), (0.5, -20), (1.0, 5)]:
        img = textured(1800 if scale < 1 else 600, 1300 if scale < 1 else 600, seed=int(scale * 10))
        h, w = img.shape[:2]
        M = sim_M(scale, deg, (w * 0.5, h * 0.5))
        flow = bump_flow(7.0)
        ones = np.ones((S, S), np.float32)
        full = fullres_warp(img, flow, M, ones)
        # high-res source pre-blurred slightly so the reference crop and downscale agree
        crop0 = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        crop_full = cv2.warpAffine(full, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        ref = ref_warp(crop0, flow).astype(np.uint8)
        c = slice(40, S - 40)
        # recover the displacement of each result vs the unwarped crop; compare
        f_ref = _farneback(crop0, ref)[c, c]
        f_full = _farneback(crop0, crop_full)[c, c]
        # expected backward flow: out[p]=in[p+d]  -> content moves by -d
        mask = (np.hypot(*bump_flow(1.0)) > 0.3)[c, c]
        err = np.abs(f_ref - f_full)[mask]
        print(f"  scale={scale:.2f} deg={deg}: |flow_ref - flow_full| mean={err.mean():.3f}px  "
              f"p95={np.percentile(err, 95):.3f}px")
        assert err.mean() < 0.25 and np.percentile(err, 95) < 1.0


def test_sign_convention():
    """A +dx backward flow samples to the right => content moves LEFT (same as warp())."""
    img = np.zeros((600, 600, 3), np.uint8)
    cv2.circle(img, (300, 300), 40, (255, 255, 255), -1)
    M = sim_M(0.5, 0, (300, 300))
    flow = np.zeros((2, S, S), np.float32)
    flow[0] = 10.0   # crop px  (= 20 orig px)
    out = fullres_warp(img, flow, M, np.ones((S, S), np.float32))
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - (300 - 20)) < 1.0, xs.mean()
    assert abs(ys.mean() - 300) < 1.0
    flow = np.zeros((2, S, S), np.float32)
    flow[1] = -5.0
    out = fullres_warp(img, flow, M, np.ones((S, S), np.float32))
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(ys.mean() - (300 + 10)) < 1.0, ys.mean()   # dy<0 samples up => content moves DOWN


def test_rotated_M_displacement_vector():
    """With a rotated M the original-space displacement must be A^-1 d (rotation applied)."""
    img = np.zeros((800, 800, 3), np.uint8)
    cv2.circle(img, (400, 400), 30, (255, 255, 255), -1)
    M = sim_M(0.5, 90, (400, 400))   # crop x axis = orig y axis (rotated 90deg)
    flow = np.zeros((2, S, S), np.float32)
    flow[0] = 8.0                    # crop +x
    out = fullres_warp(img, flow, M, np.ones((S, S), np.float32))
    ys, xs = np.nonzero(out[..., 0] > 128)
    A = M[:, :2]
    exp = np.array([400, 400]) + np.linalg.inv(A) @ np.array([8.0, 0.0])
    # content moves by -A^-1 d  (sampling at q + A^-1 d)
    exp_c = np.array([400, 400]) - np.linalg.inv(A) @ np.array([8.0, 0.0])
    assert abs(xs.mean() - exp_c[0]) < 1.0 and abs(ys.mean() - exp_c[1]) < 1.0, (xs.mean(), ys.mean(), exp_c)


def test_sharper_than_pasted():
    img = textured(1800, 1300, seed=3)
    h, w = img.shape[:2]
    M = sim_M(0.2, 8, (w * 0.5, h * 0.5))
    flow = bump_flow(7.0)
    crop = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    pred = ref_warp(crop, flow).astype(np.uint8)
    a = fullres_alpha(None, S)
    pasted = paste_back(pred, img, M, lm=None)
    full = fullres_warp(img, flow, M, a)
    Mi = np.vstack([M, [0, 0, 1]])
    c = np.array([[S / 2, S / 2, 1]]) @ np.linalg.inv(Mi).T
    cx, cy = int(c[0, 0]), int(c[0, 1])
    r = int(0.35 * S / 0.2)
    sl = (slice(max(cy - r, 0), cy + r), slice(max(cx - r, 0), cx + r))
    lap = lambda im: float(cv2.Laplacian(cv2.cvtColor(im[sl], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lp, lf, lo = lap(pasted), lap(full), lap(img)
    print(f"  Laplacian var: original={lo:.1f}  pasted={lp:.1f}  fullres={lf:.1f}")
    assert lf > 1.5 * lp


def _find_face():
    p = os.environ.get("FACE_IMG")
    if p and os.path.isfile(p):
        return p
    for pat in ("infer_input*/*.*", "../infer_input*/*.*", "../../infer_input*/*.*"):
        for f in sorted(glob.glob(os.path.join(ROOT, pat))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                return f
    return None


def test_real_face_optional():
    f = _find_face()
    if f is None:
        print("  (skipped: no face image; set FACE_IMG=path)")
        return
    try:
        from fdlib.landmarks import FaceMesh, ensure_model
        from train.align import align_image
        from train.image_io import imread
        mesh = FaceMesh(ensure_model(), with_pose=True)
    except Exception as e:  # noqa
        print(f"  (skipped: mediapipe unavailable: {e})")
        return
    bgr = imread(f)
    al = align_image(bgr, mesh, S)
    if isinstance(al, str):
        print(f"  (skipped: {al})")
        return
    flow = bump_flow(8.0)
    a = fullres_alpha(al["lm"], S, valid=al["valid"])
    full = fullres_warp(bgr, flow, al["M"], a)
    crop = al["crop"]
    pred = ref_warp(crop, flow).astype(np.uint8)
    pasted = paste_back(pred, bgr, al["M"], valid=al["valid"], lm=al["lm"])
    # compare in crop space, face region
    cf = cv2.warpAffine(full, al["M"], (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    cp = cv2.warpAffine(pasted, al["M"], (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
    m = face_blend_mask(al["lm"], S, valid=al["valid"]) > 0.9
    fr = _farneback(cp, cf)[m]
    print(f"  real face {os.path.basename(f)}: full-res vs pasted residual flow mean={np.abs(fr).mean():.3f}px")
    assert np.abs(fr).mean() < 0.6
    z = fullres_warp(bgr, np.zeros((2, S, S), np.float32), al["M"], a)
    assert int(np.abs(z.astype(int) - bgr.astype(int)).max()) <= 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa
                import traceback; traceback.print_exc(); print("FAIL", name, e); fails += 1
    print("ALL OK" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
