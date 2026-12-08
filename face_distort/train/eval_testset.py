#!/usr/bin/env python3
"""v8.4m3: evaluate one or more checkpoints on the HELD-OUT identities of a dataset (test split).

How the split works (read from generate_dataset.py / train/dataset.py / train/train.py):
  * generate_dataset.py writes a `split` column into manifest.csv BY IDENTITY
    (fdlib/split.assign_splits, --split 0.8 0.1 0.1, --seed). Every image + variant of one
    person is in exactly one of train / val / test. (--id-fraction is NOT the split; it is the
    share of x~=y identity pairs.)
  * merge_datasets.py and train/dataset.collect_rows(leak_fix=True) move an identity that is
    held out (val/test) in one source out of train in every source.
  * train.py trains on `train`, picks best.pt on `val` (so val is not fully unseen);
    `test` is never touched by training -> this script uses `test` by default.
This script loads rows with the SAME collect_rows(..., leak_fix=True) call as training, so the
test identities are exactly the ones the model never saw.

Metrics (per sample, then means), each next to the identity baseline (output = distorted input,
flow = 0) so the improvement is visible:
  epe        mean |pred_flow - gt_flow| in px at --size (all pixels)       [needs --save-flow data]
  epe_move   same, only where |gt_flow| > 0.5 px (the distorted region)
  nme        landmark error of the flow (lm_y + d(lm_y) vs lm_x) / face width
  psnr, ssim, l1  output vs GT image
  lpips      if the `lpips` package works (falls back silently; --no-lpips to skip)
Strength sweep: model(x, strength=s) for every --strength value (default 1.0 1.15 1.3 1.5).
Rows are also split by kind (distort / identity) and pose (frontal / yaw).

Examples (Windows cmd, from celeb-warp):
  python face_distort\\train\\eval_testset.py --ckpt runs\\flow_male_front_yaw_m1\\best.pt --data dataset\\dataset_male_front_yaw_m1 --device cuda --size 256 --out-dir eval_testset\\m1_on_m1
  python face_distort\\train\\eval_testset.py --ckpt runs\\flow_male_front_yaw_m1\\best.pt runs\\flow_male_front_yaw_m2\\best.pt --name m1 m2 --data dataset\\dataset_male_front_yaw_m2 --device cuda --out-dir eval_testset\\m1_vs_m2_on_m2
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p).resolve() != _HERE]
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from train.dataset import FacePairDataset, collect_rows, default_workers
from train.device import get_device
from train.infer import load_run
from train.metrics import ssim as _ssim_mean
from train.warp import sample_flow

METRICS = ("epe", "epe_move", "nme", "psnr", "ssim", "l1", "lpips")
HIGHER_BETTER = {"psnr", "ssim"}


def _per_sample(pred, x, y, flow, gt_flow, has_flow, lm_x, lm_y, has_lm, lpips_net):
    """Dict of 1-D tensors (N) for one batch."""
    pred = pred.clamp(0, 1)
    n = pred.size(0)
    out = {}
    out["l1"] = (pred - y).abs().mean(dim=(1, 2, 3))
    mse = (pred - y).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    out["psnr"] = -10.0 * mse.log10()
    out["ssim"] = torch.stack([_ssim_mean(pred[i:i + 1], y[i:i + 1]) for i in range(n)])
    nan = torch.full((n,), float("nan"), device=pred.device)
    if gt_flow is not None:
        err = (flow - gt_flow).norm(dim=1)                       # N,H,W
        out["epe"] = torch.where(has_flow.bool(), err.mean(dim=(1, 2)), nan)
        mv = (gt_flow.norm(dim=1) > 0.5).float()
        cnt = mv.sum(dim=(1, 2))
        em = (err * mv).sum(dim=(1, 2)) / cnt.clamp_min(1.0)
        out["epe_move"] = torch.where(has_flow.bool() & (cnt > 0), em, nan)
    else:
        out["epe"] = nan
        out["epe_move"] = nan
    if lm_y is not None:
        pred_x = lm_y + sample_flow(flow, lm_y)
        e = (pred_x - lm_x).norm(dim=-1).mean(dim=1)
        fw = (lm_y[:, 454] - lm_y[:, 234]).norm(dim=-1).clamp_min(1.0)
        out["nme"] = torch.where(has_lm.bool(), e / fw, nan)
    else:
        out["nme"] = nan
    if lpips_net is not None:
        with torch.no_grad():
            out["lpips"] = lpips_net(pred * 2 - 1, y * 2 - 1).view(n, -1).mean(dim=1)
    else:
        out["lpips"] = nan
    return out


def _try_lpips(device, enabled=True):
    if not enabled:
        return None, "off (--no-lpips)"
    try:
        import lpips  # noqa: F401
        from train.losses import try_lpips
        net = try_lpips(device)
        if net is None:
            return None, "unavailable (lpips import/weights failed)"
        return net, "on (vgg)"
    except Exception as e:  # pragma: no cover - depends on the PC
        return None, f"unavailable ({type(e).__name__})"


def _nanmean(v):
    a = np.asarray(v, float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")


def _fmt(v, k):
    if v is None or not np.isfinite(v):
        return "   n/a"
    if k in ("psnr",):
        return f"{v:7.3f}"
    if k in ("nme", "l1", "lpips", "ssim"):
        return f"{v:7.4f}"
    return f"{v:7.3f}"


def _label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 16), (0, 0, 0), -1)
    cv2.putText(img, text[:40], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _u8(t):
    return cv2.cvtColor((t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def _group_names(row):
    kind = row.get("kind") or "distort"
    yaw = row.get("yaw_deg")
    pose = "frontal" if (yaw is None or (isinstance(yaw, float) and math.isnan(yaw)) or abs(float(yaw)) < 8.0) else "yaw"
    return ["all", f"kind={kind}", f"pose={pose}"] + ([f"tier={row['severity_tier']}"] if row.get("severity_tier") else [])


def leak_check(test_ids, train_roots, gender, identity_maps):
    """Return (n_test_ids, n_overlap, sample) against the TRAIN split of `train_roots`."""
    try:
        rows, _ = collect_rows(train_roots, split="train", gender=gender,
                               identity_maps=identity_maps, leak_fix=True)
    except FileNotFoundError as e:
        return None, str(e)
    tr = {str(r.get("identity_id", "")) for r in rows}
    ov = sorted(i for i in test_ids if i in tr)
    return ov, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="one or more best.pt (compared side by side)")
    ap.add_argument("--name", nargs="*", default=None, help="labels for --ckpt (default: run folder names)")
    ap.add_argument("--data", nargs="+", required=True, help="dataset root(s), same as train.py --data")
    ap.add_argument("--split", default="test", help="test (default, never used in training) | val | train | all")
    ap.add_argument("--size", type=int, default=None, help="eval size (default: the checkpoint's training size, 256)")
    ap.add_argument("--strength", type=float, nargs="+", default=[1.0, 1.15, 1.3, 1.5])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default 0 on Windows)")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    ap.add_argument("--identity-map", nargs="*", default=None)
    ap.add_argument("--no-identity-pairs", action="store_true", help="drop x~=y identity rows")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all test rows")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--n-grids", type=int, default=8, help="GT | distorted | output grids to save")
    ap.add_argument("--grid-strength", type=float, nargs="*", default=None,
                    help="strengths shown in the grids (default: all --strength values)")
    ap.add_argument("--train-data", nargs="*", default=None,
                    help="optional: training dataset(s) of the checkpoint(s), to verify no test identity "
                         "is in their train split (default: the paths stored in the checkpoint, if they exist)")
    ap.add_argument("--out-dir", default="eval_testset_out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = get_device(args.device)
    names = list(args.name or [])
    for i, c in enumerate(args.ckpt):
        if i >= len(names):
            names.append(Path(c).resolve().parent.name or f"ckpt{i}")
    out_dir = Path(args.out_dir)
    (out_dir / "grids").mkdir(parents=True, exist_ok=True)

    models = []
    for c, n in zip(args.ckpt, names):
        m, cfg = load_run(c, device)
        models.append((n, c, m, cfg))
        print(f"loaded {n}: {c}  (train size {cfg['data'].get('size')}, model {cfg['model'].get('type', 'flow')}, "
              f"landmark_cond={bool(cfg['model'].get('landmark_cond'))})")
    size = int(args.size or models[0][3]["data"].get("size", 256))
    use_hm = any(bool(cfg["model"].get("landmark_cond")) for _, _, _, cfg in models)

    roots = args.data if len(args.data) > 1 else args.data[0]
    ds = FacePairDataset(roots, split=args.split, size=size, use_flow=True, use_landmarks=True,
                         use_heatmaps=use_hm, flip_p=0.0, color_jitter=0.0,
                         include_identity=not args.no_identity_pairs, gender=args.gender,
                         identity_maps=args.identity_map, leak_fix=True)
    idx = list(range(len(ds)))
    if args.max_samples and len(idx) > args.max_samples:
        rng = np.random.default_rng(args.seed)
        idx = sorted(rng.choice(len(idx), args.max_samples, replace=False).tolist())
    test_ids = sorted({str(ds.rows[i].get("identity_id", "")) for i in idx})
    n_flow = sum(1 for i in idx if ds.rows[i].get("flow_path") and os.path.exists(ds.rows[i]["flow_path"]))
    print(f"split={args.split}: {len(idx)} rows, {len(test_ids)} identities, flows on disk for {n_flow} rows "
          f"(leak-fix moved {ds.leak_report.get('n_rows_moved_to_heldout', 0)} rows; "
          f"filename-based ids={ds.leak_report.get('filename_based_ids')})")
    if ds.leak_report.get("filename_based_ids"):
        print("warning: identity ids look filename-based; the same person with 2 photos may sit in 2 splits. "
              "Pass --identity-map (identity_map.txt / identity_CelebA.txt) if the dataset was built without one.")

    # --- leak check against each checkpoint's training data ---
    leak_info = {}
    for n, c, m, cfg in models:
        tr = args.train_data
        if not tr:
            tr = cfg["data"].get("roots") or cfg["data"].get("root")
            tr = [tr] if isinstance(tr, str) else list(tr or [])
            tr = [p for p in tr if os.path.exists(os.path.join(p, "manifest.csv"))]
        if not tr:
            leak_info[n] = "not checked (training data path not found; pass --train-data)"
            continue
        ov, err = leak_check(test_ids, tr, args.gender, args.identity_map or cfg["data"].get("identity_maps"))
        if err:
            leak_info[n] = f"not checked ({err})"
        else:
            leak_info[n] = f"{len(ov)} of {len(test_ids)} test identities are in {n}'s train split" + (
                f" e.g. {ov[:5]}" if ov else " (clean)")
        print(f"leak check {n}: {leak_info[n]}")

    lpips_net, lpips_state = _try_lpips(device, not args.no_lpips)
    print(f"LPIPS: {lpips_state}")

    workers = default_workers(args.workers)
    sub = torch.utils.data.Subset(ds, idx)
    loader = torch.utils.data.DataLoader(sub, batch_size=args.batch, shuffle=False, num_workers=workers)
    row_of = {str(ds.rows[i].get("sample_id", i)): ds.rows[i] for i in idx}

    # results[(name, strength)] -> metric -> list ; baseline under name "identity"
    per = []        # per-sample dicts for CSV
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # group -> key -> metric -> list
    # choose grid samples: the most-distorted rows (largest mean GT flow) + a random few
    grid_strengths = args.grid_strength if args.grid_strength else list(args.strength)
    gmag = []
    for i in idx:
        r = ds.rows[i]
        mag = 0.0
        try:
            if r.get("kind") != "identity" and r.get("flow_path") and os.path.exists(r["flow_path"]):
                fl = np.load(r["flow_path"])
                mag = float(np.linalg.norm(fl, axis=-1).mean())
        except Exception:
            mag = 0.0
        gmag.append(mag)
    order = list(np.argsort(-np.asarray(gmag)))
    n_g = max(0, int(args.n_grids))
    rng = np.random.default_rng(args.seed + 1)
    top = [idx[j] for j in order[: (n_g + 1) // 2]]
    rest = [i for i in idx if i not in set(top) and ds.rows[i].get("kind") != "identity"]
    rnd = sorted(rng.choice(len(rest), min(len(rest), n_g - len(top)), replace=False).tolist()) if rest and n_g > len(top) else []
    grid_ids = {str(ds.rows[i].get("sample_id", i)) for i in top + [rest[j] for j in rnd]}
    grid_rows = []

    keys = [("identity", 0.0)] + [(n, float(s)) for n, *_ in models for s in args.strength]
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            gt_flow = batch["flow"].to(device)
            has_flow = batch["has_flow"].to(device)
            lm_x, lm_y = batch["lm_x"].to(device), batch["lm_y"].to(device)
            has_lm = batch["has_lm"].to(device)
            hm = batch.get("heatmaps")
            hm = hm.to(device) if hm is not None else None
            sids = [str(s) for s in batch["sample_id"]]
            outs = {}
            zero = torch.zeros_like(gt_flow)
            outs[("identity", 0.0)] = (x, zero)
            for n, c, m, cfg in models:
                hm_m = hm if cfg["model"].get("landmark_cond") else None
                for s in args.strength:
                    o = m(x, heatmaps=hm_m, strength=float(s))
                    outs[(n, float(s))] = (o["pred"], o["flow"])
            res = {}
            for k, (pred, fl) in outs.items():
                res[k] = _per_sample(pred, x, y, fl, gt_flow, has_flow, lm_x, lm_y, has_lm, lpips_net)
            for j, sid in enumerate(sids):
                row = row_of.get(sid, {})
                groups = _group_names(row)
                rec = dict(sample_id=sid, identity_id=row.get("identity_id", ""), kind=row.get("kind", ""),
                           yaw_deg=row.get("yaw_deg", ""), severity_tier=row.get("severity_tier", ""))
                for k in keys:
                    tag = "identity" if k[0] == "identity" else f"{k[0]}@{k[1]:g}"
                    for met in METRICS:
                        v = float(res[k][met][j].detach().cpu())
                        rec[f"{tag}:{met}"] = v
                        for gname in groups:
                            acc[gname][k][met].append(v)
                per.append(rec)
                if sid in grid_ids:
                    tiles = [_label(_u8(y[j]), "GT"), _label(_u8(x[j]), f"distorted {row.get('kind', '')}")]
                    for n, *_ in models:
                        for s in grid_strengths:
                            if (n, float(s)) in outs:
                                p = res[(n, float(s))]["psnr"][j].item()
                                tiles.append(_label(_u8(outs[(n, float(s))][0][j]), f"{n} s{s:g} {p:.1f}dB"))
                    grid_rows.append((sid, np.hstack(tiles)))
            if bi % 20 == 0:
                print(f"  batch {bi + 1}/{len(loader)}  {time.time() - t0:.0f}s")

    # --- write grids ---
    for gi in range(0, len(grid_rows), 4):
        chunk = grid_rows[gi:gi + 4]
        img = np.vstack([r for _, r in chunk])
        cv2.imwrite(str(out_dir / "grids" / f"grid_{gi // 4:02d}.png"), img)
    # --- per-sample CSV ---
    if per:
        with open(out_dir / "per_sample.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per[0].keys()))
            w.writeheader()
            w.writerows(per)

    # --- summary ---
    summary = dict(split=args.split, data=args.data, size=size, n_rows=len(idx), n_identities=len(test_ids),
                   strengths=list(args.strength), lpips=lpips_state, leak_check=leak_info, groups={})
    lines = []
    lines.append(f"eval_testset  split={args.split}  rows={len(idx)}  identities={len(test_ids)}  size={size}  "
                 f"LPIPS={lpips_state}")
    lines.append(f"data: {args.data}")
    for n, c, *_ in models:
        lines.append(f"ckpt {n}: {c}   leak: {leak_info.get(n)}")
    lines.append("baseline 'identity' = output is the distorted input (flow 0). "
                 "lower is better for epe/epe_move/nme/l1/lpips, higher for psnr/ssim. "
                 "d = model - baseline. win = share of rows where the model beats the baseline (psnr).")
    for gname in sorted(acc, key=lambda g: (g != "all", g)):
        G = acc[gname]
        nrow = len(G[("identity", 0.0)]["psnr"])
        lines.append("")
        lines.append(f"[{gname}]  n={nrow}")
        hdr = f"{'model':<18}" + "".join(f"{m:>9}" for m in METRICS) + f"{'d_psnr':>9}{'d_epe':>9}{'win':>7}"
        lines.append(hdr)
        gsum = {}
        base = {m: _nanmean(G[("identity", 0.0)][m]) for m in METRICS}
        for k in keys:
            tag = "identity" if k[0] == "identity" else f"{k[0]}@{k[1]:g}"
            vals = {m: _nanmean(G[k][m]) for m in METRICS}
            if k[0] == "identity":
                extra = f"{'':>9}{'':>9}{'':>7}"
            else:
                dp = vals["psnr"] - base["psnr"]
                de = vals["epe"] - base["epe"] if np.isfinite(vals["epe"]) else float("nan")
                a = np.asarray(G[k]["psnr"], float)
                b = np.asarray(G[("identity", 0.0)]["psnr"], float)
                ok = np.isfinite(a) & np.isfinite(b)
                win = float((a[ok] > b[ok]).mean()) if ok.any() else float("nan")
                extra = f"{dp:+9.3f}" + (f"{de:+9.3f}" if np.isfinite(de) else f"{'n/a':>9}") + f"{win:7.2f}"
                vals["d_psnr"], vals["d_epe"], vals["win_psnr"] = dp, de, win
            lines.append(f"{tag:<18}" + "".join(f"{_fmt(vals[m], m):>9}" for m in METRICS) + extra)
            gsum[tag] = vals
        summary["groups"][gname] = dict(n=nrow, results=gsum)
    # best strength per model (all rows, by epe if flows exist else psnr)
    lines.append("")
    best = {}
    for n, *_ in models:
        cand = [(s, summary["groups"]["all"]["results"][f"{n}@{float(s):g}"]) for s in args.strength]
        if all(np.isfinite(v["epe"]) for _, v in cand):
            s_best = min(cand, key=lambda t: t[1]["epe"])[0]
            crit = "epe"
        else:
            s_best = max(cand, key=lambda t: t[1]["psnr"])[0]
            crit = "psnr"
        best[n] = dict(strength=s_best, by=crit)
        lines.append(f"best strength for {n} on this test set: {s_best:g} (by {crit}). "
                     f"Note: the test set has the training distortion distribution; real photos often need more.")
    summary["best_strength"] = best
    txt = "\n".join(lines)
    print(txt)
    (out_dir / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    json.dump(summary, open(out_dir / "summary.json", "w", encoding="utf-8"), indent=2, default=float)
    print(f"wrote {out_dir / 'summary.txt'}, summary.json, per_sample.csv, grids/ ({len(grid_rows)} rows)")


if __name__ == "__main__":
    main()
