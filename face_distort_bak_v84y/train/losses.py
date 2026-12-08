"""Training losses. Identity and LPIPS are optional (imported lazily)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .warp import sample_flow

try:
    from torchvision.models import VGG16_Weights, vgg16
    _HAS_TV = True
except Exception:
    _HAS_TV = False


def face_mask_from_landmarks(lm, size, blur=0.08):
    """Soft oval-ish mask from a tight bounding box of landmarks, Gaussian-feathered.

    Vectorized (no cv2) so it runs on GPU. Good enough for weighting the pixel loss.
    lm: (N,P,2)
    """
    n, _, _ = lm.shape
    device, dtype = lm.device, lm.dtype
    # ignore zero-padded unused landmark rows if any — use all 478
    mn = lm.amin(1)
    mx = lm.amax(1)
    cxcy = (mn + mx) / 2
    # slightly enlarge
    rad = (mx - mn) * 0.55 + 1                         # (N,2) half-axes
    ys = torch.arange(size, device=device, dtype=dtype).view(1, size, 1)
    xs = torch.arange(size, device=device, dtype=dtype).view(1, 1, size)
    nx = (xs - cxcy[:, 0].view(n, 1, 1)) / rad[:, 0].view(n, 1, 1).clamp_min(1)
    ny = (ys - cxcy[:, 1].view(n, 1, 1)) / rad[:, 1].view(n, 1, 1).clamp_min(1)
    # superellipse that falls off outside the face oval
    r2 = nx * nx + ny * ny
    mask = torch.exp(-3.0 * F.relu(r2 - 1.0))          # ≈1 inside, decays outside
    return mask.clamp(0, 1)


def masked_l1(pred, target, mask=None):
    if mask is None:
        return F.l1_loss(pred, target)
    w = mask.unsqueeze(1)
    return (w * (pred - target).abs()).sum() / w.expand_as(pred).sum().clamp_min(1e-6)


def tv_loss(flow):
    """Total variation of a (N,2,H,W) flow, in pixels / cell."""
    dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean()
    dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean()
    return dx + dy


class VGGPerceptual(nn.Module):
    """Lightweight LPIPS-like loss: L1 on VGG16 relu1_2 and relu2_2 (normalized)."""
    def __init__(self):
        super().__init__()
        if not _HAS_TV:
            raise ImportError("torchvision is required for the perceptual loss")
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        # relu1_2 = :4, relu2_2 = :9
        self.slice1 = feats[:4].eval()
        self.slice2 = feats[4:9].eval()
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def _prep(self, x):
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        a, b = self._prep(pred), self._prep(target)
        f1a, f1b = self.slice1(a), self.slice1(b)
        f2a, f2b = self.slice2(f1a), self.slice2(f1b)
        return F.l1_loss(f1a, f1b) + F.l1_loss(f2a, f2b)


def try_lpips(device):
    try:
        import lpips
        net = lpips.LPIPS(net="vgg").to(device).eval()
        for p in net.parameters():
            p.requires_grad = False
        return net
    except Exception:
        return None


def try_identity(device):
    """facenet-pytorch InceptionResnetV1 (vggface2). Returns None if unavailable."""
    try:
        from facenet_pytorch import InceptionResnetV1
        net = InceptionResnetV1(pretrained="vggface2").to(device).eval()
        for p in net.parameters():
            p.requires_grad = False
        return net
    except Exception:
        return None


def identity_loss(net, pred, target):
    x = F.interpolate(pred, size=(160, 160), mode="bilinear", align_corners=False)
    ep = net(x)
    with torch.no_grad():
        ey = net(F.interpolate(target, size=(160, 160), mode="bilinear", align_corners=False))
    ep = F.normalize(ep, dim=1)
    ey = F.normalize(ey, dim=1)
    return (1 - (ep * ey).sum(1)).mean()


def landmark_loss(flow, lm_y, lm_x, has_lm=None):
    """Convention-correct: lm_y + d(lm_y) should land on lm_x  (because y(p)=x(p+d(p)))."""
    pred_x = lm_y + sample_flow(flow, lm_y)
    err = (pred_x - lm_x).norm(dim=-1).mean(dim=1)         # N
    if has_lm is None:
        return err.mean()
    w = has_lm.float()
    return (err * w).sum() / w.sum().clamp_min(1e-6)


def flow_loss(pred, target, has_flow=None):
    mae = (pred - target).abs().mean(dim=(1, 2, 3))
    if has_flow is None:
        return mae.mean()
    w = has_flow.float()
    return (mae * w).sum() / w.sum().clamp_min(1e-6)


class LossBundle(nn.Module):
    def __init__(self, device, weights, use_mask=True, use_perc=True, use_id=False):
        super().__init__()
        self.w = weights
        self.use_mask = use_mask
        self.perc = None
        self.id_net = None
        if use_perc and weights.get("perc", 0) > 0:
            try:
                self.perc = VGGPerceptual().to(device).eval()
            except Exception as e:
                print(f"[loss] perceptual disabled ({e})")
                self.perc = None
        if use_id and weights.get("identity", 0) > 0:
            self.id_net = try_identity(device)
            if self.id_net is None:
                print("[loss] facenet-pytorch not available; identity loss off")

    def forward(self, out, batch):
        pred, y = out["pred"], batch["y"]
        mask = face_mask_from_landmarks(batch["lm_y"], pred.shape[-1]) if self.use_mask and batch["has_lm"].any() else None
        parts = {}
        parts["l1"] = masked_l1(pred, y, mask)
        if out.get("residual") is not None and self.w.get("l1_warp", 0) > 0:
            parts["l1_warp"] = masked_l1(out["warped"], y, mask)
        if self.perc is not None and self.w.get("perc", 0) > 0:
            parts["perc"] = self.perc(pred, y)
        if self.w.get("flow", 0) > 0:
            parts["flow"] = flow_loss(out["flow"], batch["flow"], batch["has_flow"])
        if self.w.get("tv", 0) > 0:
            parts["tv"] = tv_loss(out["flow"])
        if self.w.get("landmark", 0) > 0 and batch["has_lm"].any():
            parts["landmark"] = landmark_loss(out["flow"], batch["lm_y"], batch["lm_x"], batch["has_lm"])
        if self.id_net is not None and self.w.get("identity", 0) > 0:
            parts["identity"] = identity_loss(self.id_net, pred, y)
        total = pred.new_zeros(())
        for k, v in parts.items():
            total = total + float(self.w.get(k, 0.0)) * v
        parts["total"] = total
        return parts
