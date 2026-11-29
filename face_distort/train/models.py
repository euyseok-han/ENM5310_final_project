"""U-Net variants: FlowUNet (default), PixelUNet, optional landmark-heatmap conditioning."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp import warp


def _norm(ch, kind="group"):
    if kind == "batch":
        return nn.BatchNorm2d(ch)
    if kind == "instance":
        return nn.InstanceNorm2d(ch, affine=True)
    g = 8 if ch >= 8 else 1
    while g > 1 and ch % g != 0:
        g //= 2
    return nn.GroupNorm(g, ch)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, norm="group"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), _norm(cout, norm), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), _norm(cout, norm), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetBackbone(nn.Module):
    def __init__(self, cin, cout, base=32, depth=4, norm="group"):
        super().__init__()
        self.depth = depth
        chs = [base * min(2 ** i, 8) for i in range(depth)]      # cap at 8*base
        self.inc = ConvBlock(cin, chs[0], norm)
        self.down, self.down_conv = nn.ModuleList(), nn.ModuleList()
        for a, b in zip(chs, chs[1:]):
            self.down.append(nn.Conv2d(a, a, 3, stride=2, padding=1))
            self.down_conv.append(ConvBlock(a, b, norm))
        self.up, self.up_conv = nn.ModuleList(), nn.ModuleList()
        for a, b in zip(chs[::-1], chs[-2::-1]):
            self.up.append(nn.Conv2d(a, b, 1))
            self.up_conv.append(ConvBlock(b * 2, b, norm))
        self.out = nn.Conv2d(chs[0], cout, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        h = skips[0]
        for down, conv in zip(self.down, self.down_conv):
            h = conv(down(h))
            skips.append(h)
        h = skips.pop()
        for up, conv, skip in zip(self.up, self.up_conv, skips[::-1]):
            h = F.interpolate(up(h), size=skip.shape[-2:], mode="bilinear", align_corners=True)
            h = conv(torch.cat([h, skip], 1))
        return self.out(h)


class RefineHead(nn.Module):
    """Lightweight residual restoration head (3x 3x3 convs). Sees the warped image."""
    def __init__(self, ch=32, norm="group", max_res=0.3):
        super().__init__()
        self.max_res = max_res
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1, bias=False), _norm(ch, norm), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), _norm(ch, norm), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 3, 3, padding=1),
        )

    def forward(self, img):
        return self.max_res * torch.tanh(self.net(img))


class FlowUNet(nn.Module):
    """Predict restoration flow d, y_hat = warp(x, d). Optional residual refine head.

    Flow is bounded by tanh * max_disp (pixels at the current training resolution).
    """
    def __init__(self, base=32, depth=4, max_disp=40.0, refine=True, in_ch=3, norm="group",
                 refine_ch=32, padding_mode="border"):
        super().__init__()
        self.max_disp = float(max_disp)
        self.padding_mode = padding_mode
        self.backbone = UNetBackbone(in_ch, 2, base, depth, norm)
        self.refine = RefineHead(refine_ch, norm) if refine else None

    def forward(self, x, heatmaps=None, strength=1.0):
        inp = x if heatmaps is None else torch.cat([x, heatmaps], 1)
        raw = self.backbone(inp)
        flow = torch.tanh(raw) * self.max_disp * float(strength)
        warped = warp(x, flow, padding_mode=self.padding_mode)
        residual = self.refine(warped) if self.refine is not None else None
        pred = (warped + residual).clamp(0, 1) if residual is not None else warped
        return dict(pred=pred, warped=warped, flow=flow, residual=residual)


class PixelUNet(nn.Module):
    """Baseline: predict a residual image, y_hat = clamp(x + tanh(r) * scale)."""
    def __init__(self, base=32, depth=4, in_ch=3, norm="group", residual_scale=1.0):
        super().__init__()
        self.scale = residual_scale
        self.backbone = UNetBackbone(in_ch, 3, base, depth, norm)

    def forward(self, x, heatmaps=None, strength=1.0):
        inp = x if heatmaps is None else torch.cat([x, heatmaps], 1)
        residual = self.scale * torch.tanh(self.backbone(inp)) * float(strength)
        pred = (x + residual).clamp(0, 1)
        zeros = torch.zeros(x.size(0), 2, *x.shape[-2:], device=x.device, dtype=x.dtype)
        return dict(pred=pred, warped=pred, flow=zeros, residual=residual)


def build_model(cfg):
    """cfg is a dict / namespace with model.* fields."""
    m = cfg if isinstance(cfg, dict) else vars(cfg)
    typ = m.get("type", "flow")
    in_ch = 3 + (int(m.get("n_heatmaps", 0)) if m.get("landmark_cond") else 0)
    kw = dict(base=int(m.get("base_ch", 32)), depth=int(m.get("depth", 4)),
              in_ch=in_ch, norm=m.get("norm", "group"))
    if typ == "pixel":
        return PixelUNet(**kw, residual_scale=float(m.get("residual_scale", 1.0)))
    return FlowUNet(**kw, max_disp=float(m.get("max_disp", 40.0)),
                    refine=bool(m.get("refine", True)),
                    refine_ch=int(m.get("refine_ch", 32)),
                    padding_mode=m.get("padding_mode", "border"))
