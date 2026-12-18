"""Female reverse-side nostril geometry + partial-path samples (--path-fracs).
python tests/test_paths.py      (or: python -m pytest tests/test_paths.py)"""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from fdlib import distortions as D
from fdlib import pipeline as PL
from common import dataset_spec, draw as _draw, mesh2d

SIZE, SS, G = 512, 2, 256
L = mesh2d()


def pipeline_spec(gender):
    return dataset_spec(gender)


def draw(spec, i, seed=0, gender="female"):
    return _draw(spec, i, seed=seed, gender=gender)


def test_reversed_nostril_flags():
    sp = pipeline_spec("female")
    n_rev = 0
    for i in range(3000):
        P = draw(sp, i, seed=7)
        v = float(P["nostril_width"])
        if v < 0:
            assert "nostril_width" in P["reversed"] and not P["force_ala_widen"]
            n_rev += 1
        elif v > 0:
            assert P["force_ala_widen"]
    assert n_rev > 100


def test_reversed_nostril_narrows_alae():
    g = D.face_geometry(L)
    P = {k: 0.0 for k in pipeline_spec("female")}
    P.update(gender="female", nostril_width=-0.06, reversed=["nostril_width"], force_ala_widen=False)
    d = D.build_field(g, P, SIZE, G, 0.5)
    r, l = D.IDX.get("R_ALA", 129), D.IDX.get("L_ALA", 358)
    lm_x = L + D.sample_field(d, L, SIZE)
    assert abs(lm_x[l, 0] - lm_x[r, 0]) < abs(L[l, 0] - L[r, 0]) - 0.3   # narrower in x


# ---------------------------------------------------------------- path samples
def _texture():
    rng = np.random.default_rng(0)
    img = rng.random((SIZE * SS, SIZE * SS, 3)).astype(np.float32) * 255
    img = cv2.GaussianBlur(img, (0, 0), 3.0)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def _field():
    g = D.face_geometry(L)
    sp = pipeline_spec("female")
    best = None
    for i in range(60):
        P = draw(sp, i, seed=5)
        d, _, _ = D.build_and_clip_grouped(g, P, L, SIZE, G, 0.5, 2.75)
        d, _, jm = D.scale_field_to_jac(d, SIZE, min_jac=0.5)
        m = float(np.abs(d).max())
        if jm > 0.5 and (best is None or m > best[1]):
            best = (d, m)
    assert best[1] > 3.0, best[1]
    return best[0]


def _restore(x, flow):
    """y_hat(p) = x(p + flow(p)) at output resolution (the training convention)."""
    fl = cv2.resize(flow, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) * 1.0   # flow is in output px
    xs = np.arange(SIZE, dtype=np.float32)
    return cv2.remap(x, xs[None, :] + fl[..., 0], xs[:, None] + fl[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def _err(a, b, m):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32))[m].mean())


def test_parse_and_id_share():
    assert PL.parse_path_fracs(None) == () and PL.parse_path_fracs("") == () and PL.parse_path_fracs("off") == ()
    assert PL.parse_path_fracs("0.6,0.3,-0.2") == (0.6, 0.3, -0.2)
    for bad in ("0.6,0", "2.0"):
        try:
            PL.parse_path_fracs(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert abs(PL.id_pairs_expected(0.05, 5) - 0.05 * 5 / 0.95) < 1e-12        # no path samples
    e = PL.id_pairs_expected(0.05, 5, 3)
    assert abs(e / (e + 20) - 0.05) < 1e-9                                     # 5% of ALL pairs
    import generate_dataset as gd
    a = gd.build_parser().parse_args(["--input", "x", "--output", "y"])
    assert a.path_fracs is None and a.path_prob == 1.0                          # default off


def test_path_samples_convention():
    crop_ws = _texture()
    d = _field()
    interp = cv2.INTER_LANCZOS4
    y = D.apply_pull_map(crop_ws, np.zeros_like(d), SIZE, SS, interp)          # GT rendered the same way
    # full variant exactly as pipeline.process_one renders it
    u1, _ = D.invert_flow(d, SIZE)
    x1 = D.apply_pull_map(crop_ws, u1, SIZE, SS, interp)
    lm1 = L + D.sample_field(d, L, SIZE)
    face = cv2.resize((np.linalg.norm(d, axis=-1) > 0.5).astype(np.uint8), (SIZE, SIZE),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    face[:8] = face[-8:] = False; face[:, :8] = face[:, -8:] = False
    assert face.sum() > 2000

    # t = 1 reproduces the full distorted x bit-exactly
    p1 = PL.render_path_sample(crop_ws, L, d, 1.0, SIZE, SS, interp, 0.5)
    assert np.array_equal(p1["x_img"], x1) and np.array_equal(p1["dfield"], d)
    assert np.allclose(p1["lm_x"], lm1)

    e_full = _err(x1, y, face)
    prev = e_full
    for t in (0.6, 0.3, 0.02):
        pt = PL.render_path_sample(crop_ws, L, d, t, SIZE, SS, interp, 0.5)
        assert pt is not None
        assert np.allclose(pt["dfield"], t * d, atol=1e-6)                     # saved flow = t * d
        assert np.allclose(pt["lm_x"] - L, t * (lm1 - L), atol=0.05)            # landmarks scale with t
        e = _err(pt["x_img"], y, face)
        assert e < prev, (t, e, prev)                                           # closer to GT as t -> 0
        prev = e
        rec = _restore(pt["x_img"], pt["dfield"])
        assert _err(rec, y, face) < 0.5 * e, (t, _err(rec, y, face), e)        # t*d restores x_t -> y
    assert prev < 0.15 * e_full                                                 # t ~ 0 is ~GT

    # t < 0: past the GT on the opposite side; saved flow points back to the GT
    pn = PL.render_path_sample(crop_ws, L, d, -0.2, SIZE, SS, interp, 0.5)
    assert pn is not None and pn["jmin"] > 0.5
    dl_full, dl_neg = lm1 - L, pn["lm_x"] - L
    big = np.linalg.norm(dl_full, axis=1) > 1.0
    assert big.sum() > 10
    cos = (dl_full[big] * dl_neg[big]).sum(1) / (np.linalg.norm(dl_full[big], axis=1) *
                                                 np.linalg.norm(dl_neg[big], axis=1))
    assert (cos < -0.99).all()                                                  # moved the opposite way
    e = _err(pn["x_img"], y, face)
    rec = _restore(pn["x_img"], pn["dfield"])
    wrong = _restore(pn["x_img"], -pn["dfield"])
    assert _err(rec, y, face) < 0.5 * e < _err(wrong, y, face)                 # sign: back toward GT
    # x_neg and x_full sit on opposite sides of y
    assert _err(pn["x_img"], x1, face) > max(e, _err(x1, y, face)) * 0.99


def test_path_fold_is_skipped():
    d = np.zeros((G, G, 2), np.float32)
    xs = np.arange(G, dtype=np.float32) * (SIZE / G)
    d[..., 0] = 0.9 * (xs[None, :] - SIZE / 2)          # strong stretch: J = 1.9 at t=1
    assert float(D.jacobian_det(d, SIZE).min()) > 0.5
    crop_ws = _texture()
    assert PL.render_path_sample(crop_ws, L, d, 0.5, SIZE, SS, cv2.INTER_CUBIC, 0.5) is not None
    # t = -0.6 -> J = 1 - 0.54 = 0.46 <= 0.5 -> skipped
    assert PL.render_path_sample(crop_ws, L, d, -0.6, SIZE, SS, cv2.INTER_CUBIC, 0.5) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
