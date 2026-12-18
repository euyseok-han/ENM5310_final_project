"""Self-correction pairs (make_selfcorr_pairs.py): flow composition and the target-flow solve.
python tests/test_selfcorr.py      (or: python -m pytest tests/test_selfcorr.py)"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import make_selfcorr_pairs as SC


def _smooth_field(seed, amp, S=256, sig=18.0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((S, S, 2)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sig)
    f *= amp / max(float(np.abs(f).max()), 1e-6)
    return f


def _texture(S=256, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((S, S, 3)).astype(np.float32) * 255
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def test_selfcorr_composition_and_target_flow():
    S = 256
    x = _texture(S)
    d = _smooth_field(1, 7.0, S)                  # dataset flow: y(p) = x(p + d(p))
    y = SC.pull_image(x, d)
    f1 = _smooth_field(2, 4.0, S)                 # "model" flows of two passes
    f2 = _smooth_field(3, 3.0, S)
    F1 = SC.compose_pull(None, f1)
    z1 = SC.pull_image(x, F1)
    F2 = SC.compose_pull(F1, f2)
    z2 = SC.pull_image(x, F2)
    z2_chain = SC.pull_image(z1, f2)              # what run_recursive does (resample each pass)
    m = np.zeros((S, S), bool); m[24:-24, 24:-24] = True
    err = lambda a, b: float(np.abs(a.astype(np.float32) - b.astype(np.float32))[m].mean())
    assert err(z2, z2_chain) < 1.5, err(z2, z2_chain)
    for F, z in ((F1, z1), (F2, z2)):
        D_, resid = SC.solve_target_flow(d, F, mask=m)
        assert resid < 0.05, resid
        rec = SC.pull_image(z, D_)                # y_hat(p) = z(p + D(p))
        base = err(z, y)
        assert err(rec, y) < 0.25 * base and err(rec, y) < 2.0, (err(rec, y), base)
        assert err(SC.pull_image(z, d), y) > 2 * err(rec, y)   # the old flow d is NOT the right target
        # landmarks: lm_z = p + D(p) is the point of z showing y's point p
        rng = np.random.default_rng(5)
        p = rng.uniform(40, S - 40, (200, 2)).astype(np.float32)
        q = p + SC.sample_points(D_, p)
        lhs = q + SC.sample_points(F, q)              # x-location seen at q in z
        rhs = p + SC.sample_points(d, p)              # x-location seen at p in y
        assert float(np.abs(lhs - rhs).max()) < 0.05
    # identity rows: d = 0 -> D = inverse of the model's composite pull
    D0, r0 = SC.solve_target_flow(np.zeros_like(d), F1, mask=m)
    assert r0 < 0.05 and err(SC.pull_image(z1, D0), x) < 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
