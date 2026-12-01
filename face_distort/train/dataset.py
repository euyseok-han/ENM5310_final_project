"""Dataset over a face_distort generator output folder (manifest.csv)."""
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from .flip_map import FLIP_IDX, HEATMAP_IDX
from .warp import make_heatmaps


def default_workers(requested=None, fallback=2):
    """Windows spawn + DataLoader workers can hang; default to 0 there."""
    if requested is not None:
        return int(requested)
    return 0 if sys.platform == "win32" else fallback


def _read_manifest(root, split, gender="all"):
    path = os.path.join(root, "manifest.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split and split != "all":
        rows = [r for r in rows if r.get("split", "") == split]
    gender = (gender or "all").lower()
    if gender and gender != "all":
        before = len(rows)
        rows = [r for r in rows if r.get("gender", "").lower() == gender]
        if not rows:
            raise FileNotFoundError(
                f"no rows for split={split!r} gender={gender!r} in {path}. "
                "Rebuild the dataset with generate_dataset.py --gender, or drop --gender."
            )
        print(f"gender={gender}: {len(rows)}/{before} rows in split={split}")
    if not rows:
        raise FileNotFoundError(f"no rows for split={split!r} in {path}")
    return rows


def _load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _resize_rgb(img, size):
    if img.shape[0] == size and img.shape[1] == size:
        return img
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def _to_tensor(rgb):
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
    return t


class FacePairDataset(Dataset):
    def __init__(self, root, split="train", size=256, use_flow=True, use_landmarks=True,
                 use_heatmaps=False, flip_p=0.5, color_jitter=0.2, include_identity=True,
                 heatmap_sigma=3.0, rng_seed=0, gender="all"):
        self.root = root
        self.size = size
        self.use_flow = use_flow
        self.use_landmarks = use_landmarks
        self.use_heatmaps = use_heatmaps
        self.flip_p = flip_p
        self.color_jitter = color_jitter
        self.heatmap_sigma = heatmap_sigma
        rows = _read_manifest(root, split, gender=gender)
        if not include_identity:
            rows = [r for r in rows if r.get("kind") != "identity"]
        self.rows = rows
        self.flip_idx = torch.tensor(FLIP_IDX, dtype=torch.long)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = _to_tensor(_resize_rgb(_load_image(os.path.join(self.root, r["x_path"])), self.size))
        y = _to_tensor(_resize_rgb(_load_image(os.path.join(self.root, r["y_path"])), self.size))
        meta = {}
        if r.get("meta_path"):
            with open(os.path.join(self.root, r["meta_path"]), encoding="utf-8") as f:
                meta = json.load(f)
        orig = int(meta.get("size", 0) or x.shape[-1])
        scale = self.size / float(orig) if orig else 1.0

        flow = None
        has_flow = False
        fp = r.get("flow_path") or ""
        if self.use_flow and fp:
            fpath = os.path.join(self.root, fp)
            if os.path.exists(fpath):
                fl = np.load(fpath).astype(np.float32)          # (R,R,2) in ORIG pixels
                fl = cv2.resize(fl, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
                fl = torch.from_numpy(fl).permute(2, 0, 1).contiguous() * scale
                flow = fl
                has_flow = True
        if flow is None:
            flow = torch.zeros(2, self.size, self.size)

        lm_x = lm_y = torch.zeros(478, 2)
        has_lm = False
        if self.use_landmarks or self.use_heatmaps:
            if meta.get("landmarks_x") and meta.get("landmarks_y"):
                lm_x = torch.tensor(meta["landmarks_x"], dtype=torch.float32) * scale
                lm_y = torch.tensor(meta["landmarks_y"], dtype=torch.float32) * scale
                has_lm = True

        # --- geometric flip (images, flow, landmarks) then color jitter (x,y only)
        if self.flip_p > 0 and torch.rand(()) < self.flip_p:
            x = torch.flip(x, dims=[-1])
            y = torch.flip(y, dims=[-1])
            flow = torch.flip(flow, dims=[-1])
            flow[0] = -flow[0]
            if has_lm:
                s = self.size - 1
                lm_x = lm_x[self.flip_idx].clone(); lm_x[:, 0] = s - lm_x[:, 0]
                lm_y = lm_y[self.flip_idx].clone(); lm_y[:, 0] = s - lm_y[:, 0]

        if self.color_jitter > 0:
            x, y = _jitter_pair(x, y, self.color_jitter)

        sample = dict(
            x=x, y=y, flow=flow, lm_x=lm_x, lm_y=lm_y,
            has_flow=torch.tensor(has_flow), has_lm=torch.tensor(has_lm),
            sample_id=r.get("sample_id", str(i)), kind=r.get("kind", ""),
        )
        if self.use_heatmaps and has_lm:
            # heatmaps of the INPUT (distorted) landmarks, which the encoder sees
            hm = make_heatmaps(lm_x.unsqueeze(0), self.size, self.heatmap_sigma, HEATMAP_IDX)
            sample["heatmaps"] = hm.squeeze(0)
        elif self.use_heatmaps:
            sample["heatmaps"] = torch.zeros(len(HEATMAP_IDX), self.size, self.size)
        return sample


def _jitter_pair(x, y, strength):
    b = 1.0 + (torch.rand(()) * 2 - 1) * strength
    c = 1.0 + (torch.rand(()) * 2 - 1) * strength
    s = 1.0 + (torch.rand(()) * 2 - 1) * strength
    def go(t):
        t = TF.adjust_brightness(t, b.item())
        t = TF.adjust_contrast(t, c.item())
        t = TF.adjust_saturation(t, s.item())
        return t.clamp(0, 1)
    return go(x), go(y)


def make_loader(root, split, size=256, batch=8, workers=None, shuffle=None, **kw):
    ds = FacePairDataset(root, split=split, size=size, **kw)
    if shuffle is None:
        shuffle = split == "train"
    workers = default_workers(workers)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=False, drop_last=False,
                      persistent_workers=(workers > 0))
