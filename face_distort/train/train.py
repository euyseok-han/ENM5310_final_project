#!/usr/bin/env python3
"""Train a Flow-U-Net (or Pixel-U-Net baseline) on a face_distort dataset.

  python train/train.py --data dataset/ --out runs/exp1
  python train/train.py --config train/config.yaml --size 256 --batch 8 --device auto
"""
import os

# Cap BLAS/OpenMP threads before numpy/torch load. Without this, every Windows
# DataLoader worker (spawn) starts one OpenBLAS thread pool per CPU core with its
# own buffers, which exhausts the commit limit with 8 workers
# ("OpenBLAS error: Memory allocation still failed"). Workers inherit os.environ.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# Make `python train/train.py` resolve the `train` PACKAGE, not this file.
# Running a script puts its directory first on sys.path, which shadows the package
# (especially if PYTHONPATH already contains the project root).
_ROOT = Path(__file__).resolve().parents[1]
_HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p).resolve() != _HERE]
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter

from train.dataset import make_loader
from train.device import amp_enabled, autocast, get_device
from train.flip_map import HEATMAP_IDX
from train.losses import LossBundle, try_identity, try_lpips
from train.metrics import compute_metrics
from train.models import build_model
from train.viz import make_grid, to_uint8_rgb


def _deep_update(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_update(a[k], v)
        else:
            a[k] = v
    return a


def load_cfg(args):
    cfg = yaml.safe_load(open(Path(__file__).with_name("config.yaml"), encoding="utf-8"))
    if args.config:
        _deep_update(cfg, yaml.safe_load(open(args.config, encoding="utf-8")))
    # CLI overrides (None means "leave yaml as-is")
    if args.data:
        roots = list(args.data) if isinstance(args.data, (list, tuple)) else [args.data]
        cfg["data"]["roots"] = roots
        cfg["data"]["root"] = roots if len(roots) > 1 else roots[0]
    if getattr(args, "data_weights", None):
        cfg["data"]["data_weights"] = list(args.data_weights)
    if getattr(args, "identity_map", None):
        cfg["data"]["identity_maps"] = list(args.identity_map)
    if args.out: cfg["out"] = args.out
    if args.size: cfg["data"]["size"] = args.size
    if args.batch: cfg["train"]["batch"] = args.batch
    if args.epochs is not None: cfg["train"]["epochs"] = args.epochs
    if args.steps is not None: cfg["train"]["steps"] = args.steps
    if args.lr is not None: cfg["train"]["lr"] = args.lr
    if args.workers is not None:
        cfg["train"]["workers"] = args.workers
    elif sys.platform == "win32":
        cfg["train"]["workers"] = 0
    if args.device: cfg["device"] = args.device
    if args.model: cfg["model"]["type"] = args.model
    if args.base_ch: cfg["model"]["base_ch"] = args.base_ch
    if args.refine is not None: cfg["model"]["refine"] = args.refine
    if args.landmark_cond is not None: cfg["model"]["landmark_cond"] = args.landmark_cond
    if args.max_disp: cfg["model"]["max_disp"] = args.max_disp
    if args.resume: cfg["resume"] = args.resume
    if getattr(args, "init", None): cfg["init"] = args.init
    if args.amp is not None: cfg["train"]["amp"] = args.amp
    if args.gender: cfg["data"]["gender"] = args.gender
    if args.perc is not None: cfg["loss"]["perc"] = args.perc
    if args.identity is not None: cfg["loss"]["identity"] = args.identity
    if args.no_flip: cfg["data"]["flip_p"] = 0.0
    if args.seed is not None: cfg["train"]["seed"] = args.seed
    if args.log_every is not None: cfg["train"]["log_every"] = args.log_every
    if args.val_every is not None: cfg["train"]["val_every"] = args.val_every
    if args.vis_every is not None: cfg["train"]["vis_every"] = args.vis_every
    if getattr(args, "patience", None) is not None:
        cfg["train"]["patience"] = args.patience
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


@torch.no_grad()
def run_val(model, loader, device, use_amp, lpips_net, id_net, max_batches=0):
    model.eval()
    acc, n = {}, 0
    for i, batch in enumerate(loader):
        batch = _move(batch, device)
        hm = batch.get("heatmaps")
        with autocast(device, use_amp):
            out = model(batch["x"], heatmaps=hm)
        mets = compute_metrics(out, batch, lpips_net, id_net)
        for k, v in mets.items():
            acc[k] = acc.get(k, 0.0) + v
        n += 1
        if max_batches and n >= max_batches:
            break
    model.train()
    return {k: v / max(n, 1) for k, v in acc.items()}


def save_ckpt(path, model, opt, sched, step, epoch, cfg, best):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict() if sched is not None else None,
        "step": step, "epoch": epoch, "cfg": cfg, "best": best,
    }, path)


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML config (defaults to train/config.yaml)")
    ap.add_argument("--data", nargs="+", default=None,
                    help="one or more dataset roots (each has manifest.csv). "
                         "A later profile set can be added as a third dir.")
    ap.add_argument("--data-weights", nargs="+", type=float, default=None,
                    help="optional per-dataset sampling weights, same order as --data "
                         "(train split only; default equal concat)")
    ap.add_argument("--identity-map", nargs="*", default=None,
                    help="optional 'filename identity' files to unify ids across datasets")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="optional early stop after N optimizer steps")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", choices=["flow", "pixel"], default=None)
    ap.add_argument("--base-ch", type=int, default=None)
    ap.add_argument("--max-disp", type=float, default=None)
    ap.add_argument("--refine", dest="refine", action="store_true", default=None)
    ap.add_argument("--no-refine", dest="refine", action="store_false")
    ap.add_argument("--landmark-cond", dest="landmark_cond", action="store_true", default=None)
    ap.add_argument("--no-landmark-cond", dest="landmark_cond", action="store_false")
    ap.add_argument("--resume", default=None,
                    help="resume optimizer, scheduler, and step from a checkpoint")
    ap.add_argument("--init", default=None,
                    help="load model weights only (fresh optimizer/step); e.g. --init runs/flow_female_2k/best.pt")
    ap.add_argument("--amp", nargs="?", const="on", default=None,
                    help="bare --amp (or --amp on|1) enables AMP; --amp 0|off disables; default is YAML auto")
    ap.add_argument("--gender", choices=["male", "female", "all"], default=None,
                    help="filter manifest.csv by the gender column written by generate_dataset.py")
    ap.add_argument("--perc", type=float, default=None)
    ap.add_argument("--identity", type=float, default=None)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    ap.add_argument("--vis-every", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None,
                    help="stop after this many epochs without a new val-best PSNR (0=off). "
                         "Recommended: --epochs 60 --patience 8. best.pt is always the val-best. "
                         "LR already uses warmup + cosine annealing.")
    return ap


def main():
    args = build_argparser().parse_args()
    cfg = load_cfg(args)
    set_seed(int(cfg["train"]["seed"]))
    device = get_device(cfg.get("device", "auto"))
    use_amp = amp_enabled(device, cfg["train"].get("amp", "auto"))
    out_dir = Path(cfg["out"])
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w", encoding="utf-8"), sort_keys=False)
    print(f"device={device} amp={use_amp} workers={cfg['train']['workers']} gender={cfg['data'].get('gender', 'all')} out={out_dir}")

    size = int(cfg["data"]["size"])
    # scale max_disp if the user left the 256-px default but trains at another size
    if cfg["model"].get("max_disp") and size != 256 and args.max_disp is None:
        # keep the yaml number as "pixels at 256" unless they set --max-disp
        # actually yaml says "pixels at the TRAINING size". Don't auto-scale; just warn.
        pass
    if cfg["model"].get("landmark_cond"):
        cfg["model"]["n_heatmaps"] = len(HEATMAP_IDX)

    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={cfg['model']['type']} params={n_params/1e6:.2f}M  refine={cfg['model'].get('refine')}  "
          f"landmark_cond={cfg['model'].get('landmark_cond')}")

    roots = cfg["data"].get("roots") or cfg["data"]["root"]
    dkw = dict(size=size, use_flow=True, use_landmarks=True,
               use_heatmaps=bool(cfg["model"].get("landmark_cond")),
               flip_p=float(cfg["data"]["flip_p"]), color_jitter=float(cfg["data"]["color_jitter"]),
               include_identity=bool(cfg["data"].get("include_identity", True)),
               heatmap_sigma=float(cfg["data"].get("heatmap_sigma", 3.0)),
               gender=cfg["data"].get("gender", "all"),
               identity_maps=cfg["data"].get("identity_maps"),
               leak_fix=True)
    bs, nw = int(cfg["train"]["batch"]), int(cfg["train"]["workers"])
    data_w = cfg["data"].get("data_weights")
    print(f"data roots={roots}  weights={data_w or 'equal'}")
    train_loader = make_loader(roots, "train", batch=bs, workers=nw,
                               data_weights=data_w, **dkw)
    try:
        val_loader = make_loader(roots, "val", batch=bs, workers=min(nw, 2),
                                 shuffle=False, data_weights=None,
                                 **{**dkw, "flip_p": 0.0, "color_jitter": 0.0})
        print(f"early stopping / best.pt use combined val PSNR over {len(val_loader.dataset)} rows")
    except FileNotFoundError:
        val_loader = None
        print("no val split; skipping validation")

    opt = AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                weight_decay=float(cfg["train"]["weight_decay"]))
    steps_cap = int(cfg["train"].get("steps") or 0)
    epochs = int(cfg["train"]["epochs"])
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_cap if steps_cap > 0 else epochs * steps_per_epoch
    warmup = min(int(cfg["train"].get("warmup_steps", 0)), max(total_steps // 10, 1))
    cosine = CosineAnnealingLR(opt, T_max=max(total_steps - warmup, 1), eta_min=float(cfg["train"]["lr"]) * 0.05)
    if warmup > 0:
        sched = SequentialLR(opt, [LinearLR(opt, 0.1, 1.0, warmup), cosine], milestones=[warmup])
    else:
        sched = cosine

    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and device.type == "cuda"))
    bundle = LossBundle(device, cfg["loss"],
                        use_mask=bool(cfg["loss"].get("face_mask", True)),
                        use_perc=float(cfg["loss"].get("perc", 0)) > 0,
                        use_id=float(cfg["loss"].get("identity", 0)) > 0)
    lpips_net = try_lpips(device)
    id_net = bundle.id_net

    start_step, start_epoch, best = 0, 0, {"psnr": -1e9}
    if cfg.get("resume"):
        ck = torch.load(cfg["resume"], map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ck.get("sched") and sched is not None:
            sched.load_state_dict(ck["sched"])
        start_step, start_epoch = int(ck.get("step", 0)), int(ck.get("epoch", 0))
        best = ck.get("best", best)
        print(f"resumed {cfg['resume']} at step {start_step}")
    elif cfg.get("init"):
        ck = torch.load(cfg["init"], map_location=device, weights_only=False)
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"initialized weights from {cfg['init']} (optimizer/step start fresh)"
              f"; missing={len(missing)} unexpected={len(unexpected)}")

    writer = SummaryWriter(str(out_dir / "tb"))
    step = start_step
    t0 = time.time()
    model.train()
    stop = False
    patience = int(cfg["train"].get("patience") or 0)
    epochs_no_improve = 0
    if patience and val_loader is None:
        print("warning: --patience is set but there is no val split; early stopping disabled")
        patience = 0
    elif patience:
        print(f"early stopping: patience={patience} epochs without val PSNR improve "
              f"(best.pt = val-best; cosine LR over {epochs} epochs)")

    def _consider_best(mets, epoch_for_ckpt):
        nonlocal best
        if mets.get("psnr", -1e9) > best.get("psnr", -1e9):
            best = dict(mets)
            save_ckpt(out_dir / "best.pt", model, opt, sched, step, epoch_for_ckpt, cfg, best)
            print(f"  new best PSNR {best['psnr']:.3f} dB  -> {out_dir / 'best.pt'}")
            return True
        return False

    for epoch in range(start_epoch, epochs):
        improved_this_epoch = False
        for batch in train_loader:
            batch = _move(batch, device)
            opt.zero_grad(set_to_none=True)
            hm = batch.get("heatmaps")
            with autocast(device, use_amp):
                out = model(batch["x"], heatmaps=hm)
                parts = bundle(out, batch)
                loss = parts["total"]
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if cfg["train"].get("grad_clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if cfg["train"].get("grad_clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                opt.step()
            sched.step()
            step += 1

            if step % int(cfg["train"]["log_every"]) == 0 or step == 1:
                lr = opt.param_groups[0]["lr"]
                msg = " ".join(f"{k}={v.item():.4f}" for k, v in parts.items())
                print(f"[{step}/{total_steps} ep {epoch}] {msg} lr={lr:.2e}  {time.time()-t0:.0f}s")
                for k, v in parts.items():
                    writer.add_scalar(f"train/{k}", v.item(), step)
                writer.add_scalar("train/lr", lr, step)

            vis_every = int(cfg["train"].get("vis_every") or 0)
            if vis_every and step % vis_every == 0:
                grid = make_grid(batch, out, max_n=4)
                arr = to_uint8_rgb(grid)
                import cv2
                cv2.imwrite(str(out_dir / "samples" / f"step_{step:06d}.png"),
                            cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                writer.add_image("train/grid", grid, step)

            val_every = int(cfg["train"].get("val_every") or 0)
            if val_loader is not None and val_every and step % val_every == 0:
                mets = run_val(model, val_loader, device, use_amp, lpips_net, id_net)
                print("  val " + " ".join(f"{k}={v:.4f}" for k, v in mets.items()))
                for k, v in mets.items():
                    writer.add_scalar(f"val/{k}", v, step)
                if _consider_best(mets, epoch):
                    improved_this_epoch = True

            if int(cfg["train"].get("save_every") or 0) and step % int(cfg["train"]["save_every"]) == 0:
                save_ckpt(out_dir / "last.pt", model, opt, sched, step, epoch, cfg, best)

            if steps_cap and step >= steps_cap:
                stop = True
                break
        save_ckpt(out_dir / "last.pt", model, opt, sched, step, epoch + 1, cfg, best)
        if val_loader is not None:
            # always validate at end of epoch so patience is epoch-based and
            # best.pt tracks the val-best even when val_every is also set
            mets = run_val(model, val_loader, device, use_amp, lpips_net, id_net)
            print("  val " + " ".join(f"{k}={v:.4f}" for k, v in mets.items()))
            for k, v in mets.items():
                writer.add_scalar(f"val/{k}", v, step)
            if _consider_best(mets, epoch + 1):
                improved_this_epoch = True
            if improved_this_epoch:
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                print(f"  no val PSNR improve ({epochs_no_improve}"
                      f"{'/' + str(patience) if patience else ''})")
                if patience and epochs_no_improve >= patience:
                    print(f"early stopping at epoch {epoch + 1}: no val PSNR improve "
                          f"for {patience} epochs. best={best}  ckpt={out_dir / 'best.pt'}")
                    stop = True
        if stop:
            break
    writer.close()
    print(f"done. steps={step}  best={best}  ckpt={out_dir/'last.pt'}  "
          f"val-best={out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
