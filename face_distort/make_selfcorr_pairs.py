#!/usr/bin/env python3
r"""Self-correction pairs for recursion stability.

Runs a trained FlowUNet on existing dataset pairs K times in a row (like run_recursive.py), and writes
NEW pairs whose input is the model's own output after k passes and whose target is the SAME GT:

    x_k = model applied k times to x      (x = distorted input of a dataset row, or the GT itself
                                           for identity rows -> "already fine, do not keep changing")
    y   = the row's GT (unchanged)
    D_k = restoration flow from x_k back to y, in the generator convention

Windows:
  python face_distort\make_selfcorr_pairs.py --ckpt runs\flow_female_front\best.pt ^
      --data dataset\dataset_female --out dataset\selfcorr_female --passes 1,2,3 --device cuda

Conventions (same as fdlib/distortions.py, train/warp.py, pipeline.path_field):
    dataset flow d:   y(p) = x(p + d(p)),  lm_x = lm_y + d(lm_y)        (d on the y grid, output px)
    model flow f:     z(q) = x(q + f(q))                                 (backward warp, train px)
Math (all fields on the dataset grid, size S px, pixel centres at integers like cv2.remap):
    composite pull of pass k:    F_k(q) = f_k(q) + F_{k-1}(q + f_k(q)),  F_0 = 0
                                 so x_k(q) = x(q + F_k(q))   -> rendered with ONE remap of x (no blur
                                 build-up from chained resampling; run_recursive resamples each pass)
    target flow D_k solves       y(p) = x_k(p + D_k(p)) = x(p + D_k(p) + F_k(p + D_k(p)))
                                 i.e.  D_k(p) + F_k(p + D_k(p)) = d(p)
                                 fixed point  D <- d - F_k(id + D)  (start D = d; converges while
                                 |grad F_k| < 1, which the Jacobian clamp of the model output ensures)
    landmarks of x_k:            lm_k = lm_y + D_k(lm_y)
Model pass = infer.py --full-res at dataset resolution: x_k resized to the model size, flow predicted
with --strength, faded by the same face alpha (infer.fullres_alpha), upsampled to S (x S/T).
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ----------------------------------------------------------------------------- pure field math
def _grid(S):
    X, Y = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
    return X, Y


def sample_at(field, mx, my):
    """Bilinear-sample an (S,S,C) float field at absolute pixel positions (mx,my); border replicate."""
    f = np.ascontiguousarray(field, np.float32)
    return cv2.remap(f, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def compose_pull(F_prev, f):
    """F_k(q) = f(q) + F_prev(q + f(q)). Both (S,S,2) px."""
    S = f.shape[0]
    X, Y = _grid(S)
    if F_prev is None:
        return f.astype(np.float32).copy()
    return (f + sample_at(F_prev, X + f[..., 0], Y + f[..., 1])).astype(np.float32)


def solve_target_flow(d, F, iters=40, mask=None, newton_iters=25, max_step=2.0):
    """Solve D(p) + F(p + D(p)) = d(p). Returns (D, max_residual_px over mask).

    Per-pixel Newton on G(D) = D + F(p + D) - d with the local Jacobian I + grad F(p + D)
    (needed when the model's composite pull compresses strongly, e.g. eyes magnified pass after
    pass: plain fixed-point iteration D <- d - F(p + D) diverges once |grad F| ~ 1). Steps are
    clamped to max_step px; a few fixed-point steps first give a good start."""
    S = d.shape[0]
    X, Y = _grid(S)
    d = d.astype(np.float32)
    F = np.ascontiguousarray(F, np.float32)
    gF = np.stack([np.gradient(F[..., 0], axis=1), np.gradient(F[..., 0], axis=0),
                   np.gradient(F[..., 1], axis=1), np.gradient(F[..., 1], axis=0)], -1).astype(np.float32)
    D = d.copy()
    for _ in range(3):
        D = (d - sample_at(F, X + D[..., 0], Y + D[..., 1])).astype(np.float32)
    for _ in range(int(newton_iters)):
        qx, qy = X + D[..., 0], Y + D[..., 1]
        G = D + sample_at(F, qx, qy) - d
        J = sample_at(gF, qx, qy)
        a, b, c, e = 1.0 + J[..., 0], J[..., 1], J[..., 2], 1.0 + J[..., 3]
        det = a * e - b * c
        ok = np.abs(det) > 1e-3
        det = np.where(ok, det, 1.0)
        sx = np.where(ok, (e * G[..., 0] - b * G[..., 1]) / det, G[..., 0])
        sy = np.where(ok, (-c * G[..., 0] + a * G[..., 1]) / det, G[..., 1])
        n = np.sqrt(sx * sx + sy * sy)
        k = np.minimum(1.0, max_step / np.maximum(n, 1e-6))
        D = (D - np.stack([sx * k, sy * k], -1)).astype(np.float32)
        if float(np.abs(G).max()) < 1e-3:
            break
    r = D + sample_at(F, X + D[..., 0], Y + D[..., 1]) - d
    rn = np.linalg.norm(r, axis=-1)
    if mask is not None and mask.any():
        rn = rn[mask]
    return D, float(rn.max())


def pull_image(img, F, interp=cv2.INTER_CUBIC):
    """out(q) = img(q + F(q))."""
    S = F.shape[0]
    X, Y = _grid(S)
    return cv2.remap(img, X + F[..., 0], Y + F[..., 1], interp, borderMode=cv2.BORDER_REFLECT)


def sample_points(field, pts):
    """field (S,S,2) at float points (N,2) -> (N,2), bilinear."""
    pts = np.asarray(pts, np.float32)
    mx = pts[:, 0].reshape(1, -1)
    my = pts[:, 1].reshape(1, -1)
    return sample_at(field, mx, my).reshape(-1, 2)


def jacobian_min(D):
    gx_x = np.gradient(D[..., 0], axis=1); gx_y = np.gradient(D[..., 0], axis=0)
    gy_x = np.gradient(D[..., 1], axis=1); gy_y = np.gradient(D[..., 1], axis=0)
    return float(((1 + gx_x) * (1 + gy_y) - gx_y * gy_x).min())


# ----------------------------------------------------------------------------- model
def load_model(ckpt, device, size=None):
    import torch
    import yaml
    from train.flip_map import HEATMAP_IDX
    from train.models import build_model
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck.get("cfg") or yaml.safe_load(open(Path(ckpt).parent / "config.yaml", encoding="utf-8"))
    if cfg["model"].get("landmark_cond"):
        cfg["model"]["n_heatmaps"] = len(HEATMAP_IDX)
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    if size:
        cfg["data"]["size"] = int(size)
    return model, cfg


def _face_alpha(lm_T, T):
    try:
        from train.infer import fullres_alpha
        return fullres_alpha(lm_T, T)
    except Exception:  # pragma: no cover - infer import needs mediapipe; same mask via align
        from train.align import face_blend_mask
        sig = max(6.0, 0.04 * T * 1.5)
        a = face_blend_mask(lm_T, T, blur_frac=max(0.08, sig / max(T, 1)))
        a = cv2.GaussianBlur(a, (0, 0), max(3.0, sig * 0.5))
        return np.clip(a, 0, 1).astype(np.float32)


def predict_flow_S(model, cfg, img_bgr, lm_S, device, strength=1.0, use_alpha=True):
    """One model pass on an S x S crop. Returns the flow upsampled to S (S px), (S,S,2)."""
    import torch
    from train.flip_map import HEATMAP_IDX
    from train.warp import make_heatmaps
    S = img_bgr.shape[0]
    T = int(cfg["data"]["size"])
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if T != S:
        rgb = cv2.resize(rgb, (T, T), interpolation=cv2.INTER_AREA if T < S else cv2.INTER_CUBIC)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    lm_T = np.asarray(lm_S, np.float32) * (T / float(S))
    hm = None
    if cfg["model"].get("landmark_cond"):
        hm = make_heatmaps(torch.tensor(lm_T).unsqueeze(0), T,
                           float(cfg["data"].get("heatmap_sigma", 3.0)), HEATMAP_IDX).to(device)
    with torch.no_grad():
        out = model(x, heatmaps=hm, strength=float(strength))
    f = out["flow"][0].float().cpu().numpy().transpose(1, 2, 0)        # (T,T,2) T px
    if use_alpha:
        f = f * _face_alpha(lm_T, T)[..., None]
    if T != S:
        f = cv2.resize(f, (S, S), interpolation=cv2.INTER_CUBIC) * (S / float(T))
    return f.astype(np.float32)


# ----------------------------------------------------------------------------- io
def _read(path):
    data = np.fromfile(str(path), np.uint8)           # unicode-safe on Windows
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"encode failed: {path}")
    buf.tofile(str(path))


def _resolve(root, rel):
    if not rel:
        return ""
    p = Path(rel.replace("\\", os.sep).replace("/", os.sep))
    return str(p if p.is_absolute() else Path(root) / p)


def load_flow_S(path, S):
    fl = np.load(path).astype(np.float32)             # (R,R,2) in output px
    if fl.shape[0] != S:
        fl = cv2.resize(fl, (S, S), interpolation=cv2.INTER_LINEAR)
    return fl


def process_row(row, root, out, model, cfg, device, passes, strength, flow_res, min_jac, max_resid,
                use_alpha=True, fmt="png", write=True, log=None):
    """Returns list of new manifest rows."""
    meta = json.load(open(_resolve(root, row["meta_path"]), encoding="utf-8"))
    x = _read(_resolve(root, row["x_path"]))
    y_rel = row["y_path"]
    S = x.shape[0]
    lm_y = np.asarray(meta["landmarks_y"], np.float32)[:, :2]
    kind = row.get("kind", "")
    fpath = _resolve(root, row.get("flow_path", ""))
    if fpath and os.path.exists(fpath):
        d = load_flow_S(fpath, S)
    elif kind == "identity":
        d = np.zeros((S, S, 2), np.float32)
    else:
        return []
    from fdlib.distortions import face_mask
    G = S // 2
    fm = cv2.resize(face_mask(lm_y, S, G).astype(np.float32), (S, S)) > 0.5
    F = None
    z = x
    lm_z = lm_y + sample_points(d, lm_y)             # = landmarks_x
    rows = []
    for k in range(1, max(passes) + 1):
        f = predict_flow_S(model, cfg, z, lm_z, device, strength, use_alpha)
        F = compose_pull(F, f)
        z = pull_image(x, F)
        D, resid = solve_target_flow(d, F, mask=fm)
        lm_z = lm_y + sample_points(D, lm_y)
        if k not in passes:
            continue
        jm = jacobian_min(D)
        if resid > max_resid or jm <= min_jac:
            if log:
                log(f"skip {row['sample_id']} pass {k}: resid={resid:.3f}px jac_min={jm:.3f}")
            continue
        sid = f"{row['sample_id']}_sc{k}"
        xp = os.path.join("x", f"{sid}.{fmt}")
        fp = os.path.join("flow", f"{sid}.npy")
        mp = os.path.join("meta", f"{sid}.json")
        mag_f = np.linalg.norm(F, axis=-1)
        mag_D = np.linalg.norm(D, axis=-1)
        m2 = dict(meta, sample_id=sid, kind="selfcorr", x_path=xp, flow_path=fp,
                  landmarks_x=np.round(lm_z, 2).tolist(),
                  selfcorr=dict(parent=row["sample_id"], parent_kind=kind, passes=k,
                                strength=float(strength), ckpt=str(cfg.get("_ckpt", "")),
                                model_size=int(cfg["data"]["size"]), solve_resid_px=round(resid, 4),
                                jacobian_min=round(jm, 4),
                                model_disp_face_mean_px=round(float(mag_f[fm].mean()), 3),
                                target_disp_face_mean_px=round(float(mag_D[fm].mean()), 3)))
        if write:
            _write(Path(out) / xp, z)
            fl = cv2.resize(D, (flow_res, flow_res), interpolation=cv2.INTER_AREA if flow_res < S else cv2.INTER_CUBIC)
            (Path(out) / "flow").mkdir(parents=True, exist_ok=True)
            np.save(str(Path(out) / fp), fl.astype(np.float16))
            (Path(out) / "meta").mkdir(parents=True, exist_ok=True)
            with open(Path(out) / mp, "w", encoding="utf-8") as fh:
                json.dump(m2, fh)
        r2 = dict(row, sample_id=sid, kind="selfcorr", x_path=xp, y_path=y_rel, meta_path=mp, flow_path=fp,
                  selfcorr_pass=k, selfcorr_parent=row["sample_id"], selfcorr_parent_kind=kind)
        r2["_D"] = D if not write else None
        r2["_z"] = z if not write else None
        rows.append(r2)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="trained checkpoint, e.g. runs\\flow_female_front\\best.pt")
    ap.add_argument("--data", required=True, help="existing generator output folder (manifest.csv)")
    ap.add_argument("--out", required=True, help="new folder for the self-correction pairs")
    ap.add_argument("--passes", default="1,2,3", help="which recursion depths to save, e.g. 1,2,3")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--kinds", default="distort,path,identity",
                    help="source rows used (identity rows teach 'already-good face: stop changing')")
    ap.add_argument("--splits", default="train", help="source splits used ('all' for every split)")
    ap.add_argument("--gender", default="all", choices=["all", "female", "male"])
    ap.add_argument("--sample-frac", type=float, default=1.0, help="random fraction of source rows (seeded)")
    ap.add_argument("--limit", type=int, default=0, help="max source rows (after filters); 0 = all")
    ap.add_argument("--resume", action="store_true", help="skip source rows whose pairs are already in --out")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    ap.add_argument("--size", type=int, default=None, help="model input size (default: checkpoint's)")
    ap.add_argument("--flow-res", type=int, default=128)
    ap.add_argument("--min-jac", type=float, default=0.2, help="skip a pair whose target flow folds")
    ap.add_argument("--max-resid", type=float, default=0.5, help="skip if D solve residual (px, face) exceeds")
    ap.add_argument("--no-alpha", action="store_true", help="do not fade the model flow by the face alpha")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    dev = a.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    passes = sorted({int(p) for p in str(a.passes).replace(" ", "").split(",") if p})
    if not passes or min(passes) < 1:
        sys.exit("--passes must be positive integers")
    kinds = {k.strip() for k in a.kinds.split(",") if k.strip()}
    splits = None if a.splits in ("all", "") else {s.strip() for s in a.splits.split(",")}

    root = Path(a.data)
    out = Path(a.out)
    if out.resolve() == root.resolve():
        sys.exit("--out must be a NEW folder (not the source dataset)")
    out.mkdir(parents=True, exist_ok=True)
    with open(root / "manifest.csv", newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        fields = list(rd.fieldnames)
        src = list(rd)
    rows = [r for r in src if r.get("kind", "") in kinds
            and (splits is None or (r.get("split") or "train") in splits)
            and (a.gender == "all" or (r.get("gender") or "") == a.gender)]
    rng = np.random.default_rng(a.seed)
    if a.sample_frac < 1.0:
        rows = [r for r in rows if rng.random() < a.sample_frac]
    if a.limit and a.limit > 0:
        rows = rows[: a.limit]

    extra = ["selfcorr_pass", "selfcorr_parent", "selfcorr_parent_kind"]
    out_fields = fields + [f for f in extra if f not in fields]
    man = out / "manifest.csv"
    done = set()
    if man.exists():
        if not a.resume:
            sys.exit(f"{man} exists; use --resume to continue or a fresh --out")
        with open(man, newline="", encoding="utf-8") as fh:
            done = {r.get("selfcorr_parent") for r in csv.DictReader(fh)}
    model, cfg = load_model(a.ckpt, device, a.size)
    cfg["_ckpt"] = a.ckpt
    print(f"model size={cfg['data']['size']} device={device} source rows={len(rows)} "
          f"(kinds={sorted(kinds)} splits={a.splits} gender={a.gender}) passes={passes} strength={a.strength}")
    # GT images: copy once into out/gt so the folder is self-contained
    new_file = not man.exists()
    fh = open(man, "a", newline="", encoding="utf-8")
    wr = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
    if new_file:
        wr.writeheader()
    n_new = n_skip_done = n_rows = 0
    try:
        for i, r in enumerate(rows):
            if r["sample_id"] in done:
                n_skip_done += 1
                continue
            ysrc = Path(_resolve(str(root), r["y_path"]))
            ydst = out / r["y_path"].replace("\\", os.sep).replace("/", os.sep)
            if not ydst.exists():
                ydst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ysrc, ydst)
            new = process_row(r, str(root), str(out), model, cfg, device, passes, a.strength, a.flow_res,
                              a.min_jac, a.max_resid, use_alpha=not a.no_alpha, log=print)
            for nr in new:
                nr.pop("_D", None); nr.pop("_z", None)
                nr["dataset_version"] = (nr.get("dataset_version") or "") + "+selfcorr"
                wr.writerow(nr)
            fh.flush()
            n_new += len(new)
            n_rows += 1
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(rows)} source rows, {n_new} pairs written")
    finally:
        fh.close()
    json.dump(dict(ckpt=a.ckpt, data=str(root), passes=passes, strength=a.strength, kinds=sorted(kinds),
                   splits=a.splits, gender=a.gender, sample_frac=a.sample_frac, limit=a.limit,
                   pairs_written_this_run=n_new, source_rows_this_run=n_rows,
                   skipped_already_done=n_skip_done),
              open(out / "selfcorr_config.json", "w", encoding="utf-8"), indent=1)
    print(f"done: {n_new} self-correction pairs from {n_rows} source rows "
          f"(resume-skipped {n_skip_done}) -> {man}")


if __name__ == "__main__":
    main()
