"""Dataset over a face_distort generator output folder (manifest.csv).

`root` may be a single path or a list of dataset dirs. Paths in the
manifest are resolved against that dataset's root, and may also be absolute or
`../`-relative (as written by merge_datasets.py).
"""
import csv
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .flip_map import FLIP_IDX, HEATMAP_IDX
from .warp import make_heatmaps


def default_workers(requested=None, fallback=2):
    """Windows spawn + DataLoader workers can hang; default to 0 there."""
    if requested is not None:
        return int(requested)
    return 0 if sys.platform == "win32" else fallback


def _as_roots(root):
    if root is None:
        return []
    if isinstance(root, (list, tuple)):
        return [os.path.abspath(str(r)) for r in root]
    return [os.path.abspath(str(root))]


def _resolve(root, rel):
    """Resolve a manifest path against a dataset root; accept abs / ../ paths."""
    if not rel:
        return rel
    rel = rel.strip()
    if os.path.isabs(rel) and os.path.exists(rel):
        return rel
    joined = os.path.normpath(os.path.join(root, rel))
    if os.path.exists(joined):
        return joined
    if os.path.exists(rel):
        return os.path.abspath(rel)
    return joined  # let the loader raise FileNotFoundError with a clear path


def _yaw_of(row):
    v = row.get("yaw_deg")
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_identity_map(path):
    """Lines 'filename identity' (or CSV 'filename,identity'). Keys: basename and stem."""
    out = {}
    if not path:
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "," in line and " " not in line.split(",")[0]:
                parts = [p.strip() for p in line.split(",", 1)]
            else:
                parts = line.split()
            if len(parts) < 2:
                continue
            fn, ident = parts[0], parts[1]
            out[fn] = ident
            out[os.path.splitext(os.path.basename(fn))[0]] = ident
    return out


def _remap_identity(row, idmap):
    if not idmap:
        return row.get("identity_id", "")
    keys = [
        row.get("identity_id", ""),
        row.get("gt_id", ""),
        os.path.basename(row.get("y_path") or ""),
        os.path.splitext(os.path.basename(row.get("y_path") or ""))[0],
        os.path.splitext(row.get("gt_id") or "")[0],
    ]
    for k in keys:
        if k and k in idmap:
            return str(idmap[k])
    return row.get("identity_id", "")


def _read_manifest(root, split="all", gender="all"):
    path = os.path.join(root, "manifest.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split and split not in ("all", "", None):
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
        print(f"gender={gender}: {len(rows)}/{before} rows in {root} split={split}")
    if not rows:
        raise FileNotFoundError(f"no rows for split={split!r} in {path}")
    return rows


def identities_look_filename_based(rows, min_n=20):
    """True when identity_id is essentially unique per GT (filename/stem), so
    the same person in two datasets cannot be matched by id."""
    id_to_gt = {}
    for r in rows:
        id_to_gt.setdefault(r.get("identity_id", ""), set()).add(r.get("gt_id", ""))
    if not id_to_gt:
        return True
    n_multi = sum(1 for gts in id_to_gt.values() if len(gts) > 1)
    n_id = len(id_to_gt)
    n_gt = len({r.get("gt_id", "") for r in rows})
    # stems: one id per GT. Real celebrity ids: many GTs share an id.
    return n_id >= 0.9 * max(n_gt, 1) and n_multi / max(n_id, 1) < 0.10


def fix_identity_leaks(rows):
    """If an identity is val (or test) in any source, make it val/test in all.

    Returns (rows, report). Prefer keeping a row in 'val' over 'train' so a person
    who is held out in one dataset is never trained on in another.
    """
    from collections import defaultdict
    splits = defaultdict(set)
    for r in rows:
        splits[str(r.get("identity_id", ""))].add(r.get("split") or "train")
    leaked = sorted(i for i, s in splits.items() if i and "train" in s and (("val" in s) or ("test" in s)))
    moved = 0
    for r in rows:
        ident = str(r.get("identity_id", ""))
        s = splits.get(ident, set())
        if "train" in s and "val" in s and r.get("split") == "train":
            r["split"] = "val"
            moved += 1
        elif "train" in s and "test" in s and "val" not in s and r.get("split") == "train":
            r["split"] = "test"
            moved += 1
    report = dict(
        n_rows=len(rows),
        n_identities=len(splits),
        n_leaked_identities=len(leaked),
        n_rows_moved_to_heldout=moved,
        leaked_identities_sample=leaked[:20],
        filename_based_ids=identities_look_filename_based(rows),
    )
    return rows, report


def collect_rows(roots, split="train", gender="all", identity_maps=None, leak_fix=True):
    """Load and path-resolve rows from one or more dataset roots.

    Leak-fix inspects every split first, then filters. `identity_maps` is a list of
    'filename identity' files used to rewrite identity_id before the leak check.
    """
    roots = _as_roots(roots)
    idmap = {}
    for p in identity_maps or []:
        idmap.update(load_identity_map(p))
    all_rows = []
    for root in roots:
        try:
            raw = _read_manifest(root, split="all", gender=gender)
        except FileNotFoundError:
            if len(roots) == 1:
                raise
            print(f"note: no usable rows in {root}, skipping")
            continue
        for r in raw:
            r = dict(r)
            r["_root"] = root
            r["_source"] = os.path.basename(root.rstrip("\\/"))
            for key in ("x_path", "y_path", "meta_path", "flow_path"):
                if r.get(key):
                    r[key] = _resolve(root, r[key])
            if idmap:
                r["identity_id"] = _remap_identity(r, idmap)
            r["yaw_deg"] = _yaw_of(r)
            all_rows.append(r)
    if not all_rows:
        raise FileNotFoundError(f"no rows for split={split!r} in {roots}")
    report = dict(n_rows=len(all_rows), n_identities=len({r.get("identity_id") for r in all_rows}),
                  filename_based_ids=identities_look_filename_based(all_rows),
                  n_leaked_identities=0, n_rows_moved_to_heldout=0)
    if leak_fix and len(roots) >= 1:
        all_rows, report = fix_identity_leaks(all_rows)
    if split and split not in ("all", "", None):
        all_rows = [r for r in all_rows if r.get("split", "") == split]
        if not all_rows:
            raise FileNotFoundError(f"no rows for split={split!r} in {roots}")
    return all_rows, report


def _load_image(path):
    try:
        from train.image_io import imread
        img = imread(path, cv2.IMREAD_COLOR)
    except Exception:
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
                 heatmap_sigma=3.0, rng_seed=0, gender="all",
                 identity_maps=None, leak_fix=True, leak_report_out=None):
        self.root = root
        self.roots = _as_roots(root)
        self.size = size
        self.use_flow = use_flow
        self.use_landmarks = use_landmarks
        self.use_heatmaps = use_heatmaps
        self.flip_p = flip_p
        self.color_jitter = color_jitter
        self.heatmap_sigma = heatmap_sigma
        rows, report = collect_rows(self.roots, split=split, gender=gender,
                                    identity_maps=identity_maps, leak_fix=leak_fix)
        if not include_identity:
            rows = [r for r in rows if r.get("kind") != "identity"]
        self.rows = rows
        self.leak_report = report
        if leak_report_out is not None:
            leak_report_out.update(report)
        self.flip_idx = torch.tensor(FLIP_IDX, dtype=torch.long)
        if len(self.roots) > 1 or report.get("n_leaked_identities"):
            print(f"data roots={len(self.roots)} split={split} rows={len(rows)} "
                  f"ids={report.get('n_identities')} leaked_ids={report.get('n_leaked_identities')} "
                  f"moved={report.get('n_rows_moved_to_heldout')} "
                  f"filename_ids={report.get('filename_based_ids')}")

    def __len__(self):
        return len(self.rows)

    def source_weights(self, weights):
        """Per-row sampling weights from a list aligned with self.roots (default 1)."""
        if not weights:
            return None
        wmap = {os.path.abspath(r): float(w) for r, w in zip(self.roots, list(weights) + [1.0] * len(self.roots))}
        return [wmap.get(r.get("_root"), 1.0) for r in self.rows]

    def __getitem__(self, i):
        r = self.rows[i]
        x = _to_tensor(_resize_rgb(_load_image(r["x_path"]), self.size))
        y = _to_tensor(_resize_rgb(_load_image(r["y_path"]), self.size))
        meta = {}
        if r.get("meta_path"):
            with open(r["meta_path"], encoding="utf-8") as f:
                meta = json.load(f)
        orig = int(meta.get("size", 0) or x.shape[-1])
        scale = self.size / float(orig) if orig else 1.0

        flow = None
        has_flow = False
        fp = r.get("flow_path") or ""
        if self.use_flow and fp:
            if os.path.exists(fp):
                fl = np.load(fp).astype(np.float32)          # (R,R,2) in ORIG pixels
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

        yaw = r.get("yaw_deg")
        yaw_t = torch.tensor(float("nan") if yaw is None else float(yaw), dtype=torch.float32)
        sample = dict(
            x=x, y=y, flow=flow, lm_x=lm_x, lm_y=lm_y,
            has_flow=torch.tensor(has_flow), has_lm=torch.tensor(has_lm),
            sample_id=r.get("sample_id", str(i)), kind=r.get("kind", ""),
            yaw_deg=yaw_t, source=r.get("_source", ""),
        )
        if self.use_heatmaps and has_lm:
            # heatmaps of the INPUT (distorted) landmarks, which the encoder sees
            hm = make_heatmaps(lm_x.unsqueeze(0), self.size, self.heatmap_sigma, HEATMAP_IDX)
            sample["heatmaps"] = hm.squeeze(0)
        elif self.use_heatmaps:
            sample["heatmaps"] = torch.zeros(len(HEATMAP_IDX), self.size, self.size)
        return sample


def _jitter_pair(x, y, strength):
    from torchvision.transforms import functional as TF
    b = 1.0 + (torch.rand(()) * 2 - 1) * strength
    c = 1.0 + (torch.rand(()) * 2 - 1) * strength
    s = 1.0 + (torch.rand(()) * 2 - 1) * strength
    def go(t):
        t = TF.adjust_brightness(t, b.item())
        t = TF.adjust_contrast(t, c.item())
        t = TF.adjust_saturation(t, s.item())
        return t.clamp(0, 1)
    return go(x), go(y)


def _worker_init(_wid):
    """Keep each DataLoader worker single-threaded (cv2 / torch / BLAS)."""
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    torch.set_num_threads(1)


def make_loader(root, split, size=256, batch=8, workers=None, shuffle=None,
                data_weights=None, **kw):
    ds = FacePairDataset(root, split=split, size=size, **kw)
    if shuffle is None:
        shuffle = split == "train"
    workers = default_workers(workers)
    sampler = None
    w = ds.source_weights(data_weights) if (data_weights and split == "train") else None
    if w is not None and any(abs(x - w[0]) > 1e-9 for x in w):
        sampler = WeightedRandomSampler(w, num_samples=len(ds), replacement=True)
        shuffle = False
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, sampler=sampler,
                      num_workers=workers, pin_memory=False, drop_last=False,
                      persistent_workers=(workers > 0),
                      worker_init_fn=_worker_init if workers > 0 else None)
