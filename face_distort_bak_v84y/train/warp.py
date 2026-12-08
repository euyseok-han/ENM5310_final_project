"""Backward warp used by FlowUNet, matching the generator's restoration flow.

Generator convention (fdlib.distortions):
    y(p) = x(p + d(p))
where d is in OUTPUT pixels and is defined on the y (and output) grid.
That is exactly what `grid_sample` does: output[p] = input[p + d(p)].

`flow` is stored as (N, 2, H, W) with channel 0 = dx (pixels, + right) and
channel 1 = dy (pixels, + down).
"""
import torch
import torch.nn.functional as F


def flow_to_grid(flow, align_corners=True):
    """Convert a pixel flow field (N,2,H,W) to a grid_sample grid (N,H,W,2) in [-1,1]."""
    n, _, h, w = flow.shape
    device, dtype = flow.device, flow.dtype
    # pixel centres at integer locations 0..W-1 / 0..H-1
    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    x = grid_x + flow[:, 0]
    y = grid_y + flow[:, 1]
    if align_corners:
        gx = 2.0 * x / max(w - 1, 1) - 1.0
        gy = 2.0 * y / max(h - 1, 1) - 1.0
    else:
        gx = 2.0 * (x + 0.5) / w - 1.0
        gy = 2.0 * (y + 0.5) / h - 1.0
    return torch.stack([gx, gy], dim=-1)


def warp(img, flow, align_corners=True, padding_mode="border"):
    """Backward-warp `img` with pixel flow `flow`: out[p] = img[p + flow[p]].

    padding_mode: 'border' (replicate) or 'reflection'.
    """
    # grid_sample is picky about mixed AMP dtypes (Half flow vs Float grid/image)
    img, flow = img.float(), flow.float()
    grid = flow_to_grid(flow, align_corners=align_corners)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode=padding_mode,
                         align_corners=align_corners)


def sample_flow(flow, points, align_corners=True):
    """Bilinear-sample (N,2,H,W) flow at pixel points (N,P,2) -> (N,P,2)."""
    n, _, h, w = flow.shape
    if align_corners:
        gx = 2.0 * points[..., 0] / max(w - 1, 1) - 1.0
        gy = 2.0 * points[..., 1] / max(h - 1, 1) - 1.0
    else:
        gx = 2.0 * (points[..., 0] + 0.5) / w - 1.0
        gy = 2.0 * (points[..., 1] + 0.5) / h - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)          # N,P,1,2
    flow, grid = flow.float(), grid.float()
    out = F.grid_sample(flow, grid, mode="bilinear", padding_mode="border",
                        align_corners=align_corners)           # N,2,P,1
    return out.squeeze(-1).permute(0, 2, 1)


def make_heatmaps(points, size, sigma=3.0, idx=None):
    """Render Gaussian landmark heatmaps.

    points: (N,P,2) pixel coords of all 478 (or P) landmarks.
    idx: optional iterable of landmark indices to render (K,). Output (N,K,H,W).
    """
    if idx is not None:
        points = points[:, list(idx)]
    n, k, _ = points.shape
    device, dtype = points.device, points.dtype
    ys = torch.arange(size, device=device, dtype=dtype).view(1, 1, size, 1)
    xs = torch.arange(size, device=device, dtype=dtype).view(1, 1, 1, size)
    px = points[..., 0].view(n, k, 1, 1)
    py = points[..., 1].view(n, k, 1, 1)
    return torch.exp(-0.5 * ((xs - px) ** 2 + (ys - py) ** 2) / (sigma ** 2))
