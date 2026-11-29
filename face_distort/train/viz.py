"""x | pred | y | flow-color grids for TensorBoard / PNG dumps."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def flow_to_color(flow, max_r=None):
    """Simple HSV-style optical-flow colouring, returns (N,3,H,W) in [0,1]."""
    dx, dy = flow[:, 0], flow[:, 1]
    rad = torch.sqrt(dx * dx + dy * dy)
    ang = torch.atan2(dy, dx)                           # [-pi, pi]
    if max_r is None:
        # floor so typical 5–10 px flows stay visible (otherwise near-white)
        max_r = rad.amax(dim=(1, 2), keepdim=True).clamp_min(8.0)
    h = (ang + math.pi) / (2 * math.pi)                 # [0,1]
    s = (rad / (max_r + 1e-6)).clamp(0, 1)
    v = torch.ones_like(s)
    rgb = _hsv_to_rgb(h, s, v)
    return rgb


def _hsv_to_rgb(h, s, v):
    # h,s,v: (N,H,W)
    i = (h * 6).floor()
    f = h * 6 - i
    i = i.to(dtype=torch.int64) % 6
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    n, ht, wt = h.shape
    stack = torch.stack([
        torch.stack([v, t, p, p, q, v], 1),
        torch.stack([q, v, v, t, p, p], 1),
        torch.stack([p, p, q, v, v, t], 1),
    ], 1)                                               # N,3,6,H,W
    idx = i.unsqueeze(1).expand(-1, 3, -1, -1)          # N,3,H,W
    # gather over the 6-hue bin
    out = torch.gather(stack, 2, idx.unsqueeze(2)).squeeze(2)
    return out.clamp(0, 1)


def make_grid(batch, out, max_n=4, flow_scale=None):
    """Return a (3, H, 4*W * n? actually a wide image) uint-ready float grid:
    for each sample: x | pred | y | flow
    """
    x, pred, y = batch["x"], out["pred"].clamp(0, 1), batch["y"]
    n = min(x.size(0), max_n)
    flow = out.get("flow")
    color = flow_to_color(flow[:n], max_r=flow_scale) if flow is not None else torch.zeros_like(x[:n])
    rows = []
    for i in range(n):
        rows.append(torch.cat([x[i], pred[i], y[i], color[i]], dim=-1))
    return torch.cat(rows, dim=-2)                      # 3, nH, 4W


def to_uint8_rgb(chw):
    t = (chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return t
