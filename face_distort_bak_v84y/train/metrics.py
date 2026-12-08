"""Validation / test metrics: L1, PSNR, SSIM, LPIPS (opt), landmark NME, identity cosine (opt)."""
import math

import torch
import torch.nn.functional as F

from .warp import sample_flow


def psnr(pred, target, eps=1e-8):
    mse = (pred - target).pow(2).mean(dim=(1, 2, 3)).clamp_min(eps)
    return (-10.0 * mse.log10()).mean()


def ssim(pred, target, window=11, c1=0.01 ** 2, c2=0.03 ** 2):
    """Mean SSIM over a batch of (N,3,H,W) images in [0,1]."""
    pad = window // 2
    ch = pred.size(1)
    w = _fspecial_gauss(window, 1.5, pred.device, pred.dtype).expand(ch, 1, -1, -1)
    mu_x = F.conv2d(pred, w, padding=pad, groups=ch)
    mu_y = F.conv2d(target, w, padding=pad, groups=ch)
    sig_x = F.conv2d(pred * pred, w, padding=pad, groups=ch) - mu_x ** 2
    sig_y = F.conv2d(target * target, w, padding=pad, groups=ch) - mu_y ** 2
    sig_xy = F.conv2d(pred * target, w, padding=pad, groups=ch) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2)
    return (num / den.clamp_min(1e-8)).mean()


def _fspecial_gauss(k, sigma, device, dtype):
    ax = torch.arange(k, device=device, dtype=dtype) - (k - 1) / 2
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k2 = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    k2 = k2 / k2.sum()
    return k2.view(1, 1, k, k)


def landmark_nme(flow, lm_y, lm_x, has_lm=None):
    """Normalized mean error: ||(lm_y + d(lm_y)) - lm_x|| / face-width (ear to ear, idx 234-454)."""
    pred_x = lm_y + sample_flow(flow, lm_y)
    err = (pred_x - lm_x).norm(dim=-1).mean(dim=1)             # N
    fw = (lm_y[:, 454] - lm_y[:, 234]).norm(dim=-1).clamp_min(1.0)
    nme = err / fw
    if has_lm is None:
        return nme.mean()
    w = has_lm.float()
    return (nme * w).sum() / w.sum().clamp_min(1e-6)


@torch.no_grad()
def identity_cosine(id_net, pred, target):
    a = F.interpolate(pred, size=(160, 160), mode="bilinear", align_corners=False)
    b = F.interpolate(target, size=(160, 160), mode="bilinear", align_corners=False)
    ea, eb = F.normalize(id_net(a), dim=1), F.normalize(id_net(b), dim=1)
    return (ea * eb).sum(1).mean()


@torch.no_grad()
def compute_metrics(out, batch, lpips_net=None, id_net=None):
    pred, y = out["pred"].clamp(0, 1), batch["y"]
    m = {
        "l1": F.l1_loss(pred, y).item(),
        "psnr": psnr(pred, y).item(),
        "ssim": ssim(pred, y).item(),
    }
    if out.get("flow") is not None and batch.get("has_lm") is not None and batch["has_lm"].any():
        m["nme"] = landmark_nme(out["flow"], batch["lm_y"], batch["lm_x"], batch["has_lm"]).item()
    if lpips_net is not None:
        # lpips wants [-1,1]
        m["lpips"] = lpips_net(pred * 2 - 1, y * 2 - 1).mean().item()
    if id_net is not None:
        m["id_cos"] = identity_cosine(id_net, pred, y).item()
    return m


@torch.no_grad()
def compute_metrics_each(out, batch, lpips_net=None, id_net=None):
    """Per-sample metrics as 1-D tensors of length N (for yaw-bin rollups)."""
    pred, y = out["pred"].clamp(0, 1), batch["y"]
    l1 = (pred - y).abs().mean(dim=(1, 2, 3))
    mse = (pred - y).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-8)
    p = -10.0 * mse.log10()
    # SSIM per item: compute on unsqueezed singles to reuse the mean implementation
    s = torch.stack([ssim(pred[i:i+1], y[i:i+1]) for i in range(pred.size(0))])
    m = {"l1": l1, "psnr": p, "ssim": s}
    if out.get("flow") is not None and batch.get("has_lm") is not None:
        pred_x = batch["lm_y"] + sample_flow(out["flow"], batch["lm_y"])
        err = (pred_x - batch["lm_x"]).norm(dim=-1).mean(dim=1)
        fw = (batch["lm_y"][:, 454] - batch["lm_y"][:, 234]).norm(dim=-1).clamp_min(1.0)
        nme = err / fw
        if batch.get("has_lm") is not None:
            nme = torch.where(batch["has_lm"].bool(), nme, torch.full_like(nme, float("nan")))
        m["nme"] = nme
    if lpips_net is not None:
        m["lpips"] = lpips_net(pred * 2 - 1, y * 2 - 1).view(pred.size(0), -1).mean(dim=1)
    if id_net is not None:
        a = F.interpolate(pred, size=(160, 160), mode="bilinear", align_corners=False)
        b = F.interpolate(y, size=(160, 160), mode="bilinear", align_corners=False)
        ea, eb = F.normalize(id_net(a), dim=1), F.normalize(id_net(b), dim=1)
        m["id_cos"] = (ea * eb).sum(1)
    return m
