#!/usr/bin/env python3
"""Beauty-score EVALUATION for celeb-warp (never a training signal).

Scorer: the SCUT-FBP5500 authors' ResNet-18 (scores ~1..5, mean of 60 human ratings),
re-saved for Python 3 by Gustrd/SCUT-FBP5500-PyTorch-Model (resnet18_py3.pth, 89.5 MB,
SHA-256 pinned, auto-downloaded to %USERPROFILE%\\.cache\\celeb-warp\\eval).

Preprocessing (identical to the authors' forward.py): RGB, resize 256x256 -> centre-crop 224
-> ImageNet mean/std.  Their images are tight frontal 350x350 crops, so by default we cut the
same kind of crop from your photo ("--crop face", calibrated on SCUT-FBP5500 itself: the
face-oval + extrapolated-hairline box is 0.55 x 0.70 of the frame, centre (0.50, 0.535)).

IMPORTANT (fair comparison): the crop box is computed ONCE from the BEFORE image (MediaPipe
landmarks) and the exact same pixel box is applied to the AFTER image(s).  The score difference
therefore reflects the face change, not a re-framing.  The box comes from the "before" image
only, never from the corrected one.

Modes (pick one):
  (a) --infer-dir DIR [--input ORIG_DIR]    folder written by train/infer.py
        after  = <stem>_fullres.png (preferred; geometry-only remap of the original photo)
                 else <stem>_pasted.png          (--which fullres|pasted|auto)
        before = same-stem file in --input, else the LEFT HALF of the
                 <stem>_full_before_after[_fullres].png composite (infer writes
                 hstack([original, result]); the halves are unambiguous).
  (b) --before DIR --after DIR              matched by file-name stem
                 (a trailing _fullres / _pasted / _aligned_out is ignored).
  (c) --passes DIR0 DIR1 ... DIRN           DIR0 = original photos, DIRk = output of pass k
                 (same stems).  Reports mean score per pass, so you can see "rises, then plateaus
                 or drops".  tools: train/run_recursive.py makes these folders for you.
                 Pass numbers can NOT be read from infer.py file names (they carry no pass
                 number), hence the explicit folder list.

Examples (Windows cmd, from celeb-warp, .venv active):
  python face_distort\\train\\eval_beauty.py --infer-dir infer_out_s10 --input infer_input --out-dir beauty_s10
  python face_distort\\train\\eval_beauty.py --before infer_input --after infer_out_s10 --identity
  python face_distort\\train\\eval_beauty.py --passes infer_input rec\\p01 rec\\p02 rec\\p03 --out-dir beauty_rec

Output: <out-dir>\\beauty_per_image.csv, beauty_summary.txt/json (printed too).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import urllib.request
from collections import OrderedDict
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
import torch.nn as nn
from PIL import Image

# ----------------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------------
WEIGHTS_URL = "https://huggingface.co/Gustrd/SCUT-FBP5500-PyTorch-Model/resolve/main/resnet18_py3.pth"
WEIGHTS_SHA256 = "00d406a1d9bfb665ac760f260178b20034a0e4c954e01b19fc502012d486c8a4"
WEIGHTS_NAME = "scut_resnet18_py3.pth"          # same cache name as celeb-warp_eval.zip (shared cache)
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# crop calibration measured on SCUT-FBP5500 (300 random images, MediaPipe, see README):
# oval-with-hairline bbox / frame: height 0.695, width 0.546, centre (0.504, 0.535)
SCUT_H, SCUT_W, SCUT_CX, SCUT_CY = 0.695, 0.546, 0.504, 0.535


def cache_dir():
    d = os.environ.get("CELEB_WARP_CACHE")
    p = Path(d) if d else Path.home() / ".cache" / "celeb-warp" / "eval"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_weights(path=None):
    p = Path(path) if path else cache_dir() / WEIGHTS_NAME
    if p.exists() and _sha256(p) == WEIGHTS_SHA256:
        return p
    if p.exists():
        if path:
            print(f"[beauty] WARNING: {p} has a different SHA-256 than the pinned resnet18_py3.pth; using it anyway")
            return p
        p.unlink()
    print(f"[beauty] downloading SCUT-FBP5500 ResNet-18 (89.5 MB) -> {p}")
    tmp = p.with_suffix(".part")
    try:
        req = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "celeb-warp-eval"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if total:
                    print(f"\r[beauty]   {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
        if _sha256(tmp) != WEIGHTS_SHA256:
            raise RuntimeError("SHA-256 mismatch after download")
        os.replace(tmp, p)
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        sys.exit(f"[beauty] download failed ({e}).\n"
                 f"  Download manually in a browser:\n    {WEIGHTS_URL}\n"
                 f"  and save it as:\n    {p}\n  (or pass --weights PATH_TO_resnet18_py3.pth)")
    return p


class _Block(nn.Module):
    def __init__(self, i, o, stride=1, down=None):
        super().__init__()
        self.group1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(i, o, 3, stride, 1, bias=False)), ("bn1", nn.BatchNorm2d(o)),
            ("relu1", nn.ReLU(inplace=True)),
            ("conv2", nn.Conv2d(o, o, 3, 1, 1, bias=False)), ("bn2", nn.BatchNorm2d(o))]))
        self.relu = nn.Sequential(nn.ReLU(inplace=True))
        self.downsample = down

    def forward(self, x):
        r = x if self.downsample is None else self.downsample(x)
        return self.relu(self.group1(x) + r)


class ScutResNet18(nn.Module):
    """ResNet-18 with the SCUT-FBP5500 authors' parameter names (group1/layerN/group2.fullyconnected),
    NOT torchvision's (torchvision.resnet18().load_state_dict fails on these weights)."""

    def __init__(self):
        super().__init__()
        self.group1 = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 64, 7, 2, 3, bias=False)), ("bn1", nn.BatchNorm2d(64)),
            ("relu1", nn.ReLU(inplace=True)), ("maxpool", nn.MaxPool2d(3, 2, 1))]))
        inp, layers = 64, []
        for planes, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            down = None
            if stride != 1 or inp != planes:
                down = nn.Sequential(nn.Conv2d(inp, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
            layers.append(nn.Sequential(_Block(inp, planes, stride, down), _Block(planes, planes)))
            inp = planes
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.avgpool = nn.Sequential(nn.AdaptiveAvgPool2d(1))
        self.group2 = nn.Sequential(OrderedDict([("fullyconnected", nn.Linear(512, 1))]))

    def forward(self, x):
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.group1(x)))))
        return self.group2(self.avgpool(x).flatten(1)).squeeze(1)


class BeautyScorer:
    def __init__(self, device, weights=None):
        self.device = device
        net = ScutResNet18()
        p = ensure_weights(weights)
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:                       # file also holds optimizer state of an old torch
            ck = torch.load(p, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck, strict=True)
        self.net = net.to(device).eval()

    @torch.no_grad()
    def score_rgb256(self, imgs, bs=32):
        """imgs: list of 256x256x3 uint8 RGB arrays. Centre-crops 224 (authors' eval transform)."""
        out = []
        for i in range(0, len(imgs), bs):
            a = np.stack([im[16:240, 16:240] for im in imgs[i:i + bs]]).astype(np.float32) / 255.0
            a = (a - MEAN) / STD
            x = torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(self.device)
            out.extend(self.net(x).float().cpu().tolist())
        return out


# ----------------------------------------------------------------------------------------
# images / crops
# ----------------------------------------------------------------------------------------
try:
    from train.image_io import imread as _imread
except Exception:                                   # pragma: no cover
    _imread = None


def read_bgr(path):
    if _imread is not None:
        return _imread(path, cv2.IMREAD_COLOR)
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class FaceBox:
    """Computes the SCUT-style square crop box (x0, y0, side) from the BEFORE image."""

    def __init__(self):
        from fdlib.landmarks import FaceMesh, ensure_model, GROUPS, forehead_points
        self._G, self._fp = GROUPS, forehead_points
        self.mesh = FaceMesh(ensure_model())

    def box(self, bgr):
        faces = self.mesh.detect(bgr)
        if not faces:
            return None
        lm = max(faces, key=lambda l: float(np.ptp(l[:, 0]) * np.ptp(l[:, 1])))   # biggest face
        P = np.vstack([lm[self._G["face_oval"]], self._fp(lm, 0.5)])
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        side = 0.5 * ((y1 - y0) / SCUT_H + (x1 - x0) / SCUT_W)
        cx = (x0 + x1) / 2 - (SCUT_CX - 0.5) * side
        cy = (y0 + y1) / 2 - (SCUT_CY - 0.5) * side
        return (cx - side / 2, cy - side / 2, side)

    def close(self):
        try:
            self.mesh.close()
        except Exception:
            pass


def crop256(bgr, box):
    """Cut the square `box` (x0, y0, side) from bgr (replicate-padded outside the frame),
    resize to 256x256 with PIL bilinear (= the authors' Resize), return RGB uint8 + out-of-frame fraction."""
    x0, y0, s = box
    x0, y0, s = int(round(x0)), int(round(y0)), max(int(round(s)), 8)
    h, w = bgr.shape[:2]
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + s - w), max(0, y0 + s - h)
    img = bgr
    if pl or pt or pr or pb:
        img = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    roi = img[y0 + pt:y0 + pt + s, x0 + pl:x0 + pl + s]
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    out = np.asarray(Image.fromarray(rgb).resize((256, 256), Image.BILINEAR))
    oob = 1.0 - (min(x0 + s, w) - max(x0, 0)) * (min(y0 + s, h) - max(y0, 0)) / float(s * s)
    return out, max(0.0, oob)


def full256(bgr):
    """--crop full: authors' transform on the whole photo (shorter side -> 256, centre 256 square)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    k = 256.0 / min(h, w)
    nh, nw = max(256, round(h * k)), max(256, round(w * k))
    im = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    y, x = (nh - 256) // 2, (nw - 256) // 2
    return im[y:y + 256, x:x + 256]


def jitter_boxes(box, k, seed):
    """k deterministic jitters of a box: shift +-3% of side, scale +-5%. Same for before/after."""
    rng = np.random.RandomState(seed)
    x0, y0, s = box
    out = []
    for _ in range(k):
        s2 = s * (1 + rng.uniform(-0.05, 0.05))
        cx = x0 + s / 2 + rng.uniform(-0.03, 0.03) * s
        cy = y0 + s / 2 + rng.uniform(-0.03, 0.03) * s
        out.append((cx - s2 / 2, cy - s2 / 2, s2))
    return out


# ----------------------------------------------------------------------------------------
# file discovery / pairing
# ----------------------------------------------------------------------------------------
_COMPOSITES = ("_full_before_after_fullres", "_full_before_after", "_before_after")
_KNOWN = _COMPOSITES + ("_aligned_out", "_pasted", "_fullres")
_STRIP = re.compile(r"(_fullres|_pasted|_aligned_out)+$")


def list_images(d):
    d = Path(d)
    if not d.is_dir():
        sys.exit(f"[beauty] not a folder: {d}")
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def norm_stem(stem):
    return _STRIP.sub("", stem)


def classify_infer_name(stem):
    """-> (base_stem, kind) with kind in composite_fr / composite / ba / aligned / pasted / fullres / None"""
    for suf, kind in (("_full_before_after_fullres", "composite_fr"), ("_full_before_after", "composite"),
                      ("_before_after", "ba"), ("_aligned_out", "aligned"),
                      ("_pasted", "pasted"), ("_fullres", "fullres")):
        if stem.endswith(suf):
            return stem[:-len(suf)], kind
    return stem, None


def plain_dir_map(d):
    """stem -> path for a generic folder. Infer-style folders: _fullres preferred, then _pasted, then plain;
    composites / aligned crops / before_after strips are ignored (they are not whole photos)."""
    cand = {}
    rank = {"fullres": 0, "pasted": 1, None: 2}
    for p in list_images(d):
        base, kind = classify_infer_name(p.stem)
        if kind in ("composite_fr", "composite", "ba", "aligned"):
            continue
        base = norm_stem(p.stem)
        r = rank[kind]
        if base not in cand or r < cand[base][0]:
            cand[base] = (r, p)
    return {k: v[1] for k, v in cand.items()}


def find_original(input_dir_map, stem):
    return input_dir_map.get(stem)


def pairs_infer_dir(infer_dir, input_dir, which):
    files = {}
    for p in list_images(infer_dir):
        base, kind = classify_infer_name(p.stem)
        if kind:
            files.setdefault(base, {})[kind] = p
    if not files:
        sys.exit(f"[beauty] no infer.py outputs (*_fullres.png / *_pasted.png) in {infer_dir}")
    if which == "auto":
        which = "fullres" if any("fullres" in v for v in files.values()) else "pasted"
    if which == "fullres" and not any("fullres" in v for v in files.values()):
        sys.exit("[beauty] no *_fullres.png in that folder; run infer.py with --full-res or use --which pasted")
    imap = None
    if input_dir:
        imap = {}
        for p in list_images(input_dir):
            imap[p.stem] = p
    pairs, skipped = [], []
    for stem in sorted(files):
        f = files[stem]
        after = f.get(which)
        if after is None:
            skipped.append((stem, f"no *_{which}.png"))
            continue
        if imap is not None:
            b = imap.get(stem)
            if b is None:
                skipped.append((stem, "original not found in --input"))
                continue
            pairs.append(dict(stem=stem, before=("file", b), after=("file", after)))
            continue
        comp = f.get("composite_fr" if which == "fullres" else "composite") or f.get("composite_fr") or f.get("composite")
        if comp is None:
            skipped.append((stem, "no before_after composite and no --input given"))
            continue
        pairs.append(dict(stem=stem, before=("left_half", comp), after=("file", after)))
    return pairs, skipped, which


def pairs_before_after(before_dir, after_dir):
    b, a = plain_dir_map(before_dir), plain_dir_map(after_dir)
    common = sorted(set(b) & set(a))
    if not common:
        sys.exit("[beauty] no file-name stems in common.\n  before examples: %s\n  after examples:  %s"
                 % (sorted(b)[:3], sorted(a)[:3]))
    skipped = [(s, "only in --before") for s in sorted(set(b) - set(a))] + \
              [(s, "only in --after") for s in sorted(set(a) - set(b))]
    return [dict(stem=s, before=("file", b[s]), after=("file", a[s])) for s in common], skipped


def load_side(spec):
    kind, p = spec
    img = read_bgr(p)
    if img is None:
        return None
    if kind == "left_half":
        w = img.shape[1]
        if w % 2:
            return None
        img = img[:, :w // 2]
    return img


# ----------------------------------------------------------------------------------------
# stats
# ----------------------------------------------------------------------------------------
def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, np.float64)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    m = x[rng.randint(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(before, after, eps):
    d = np.asarray(after) - np.asarray(before)
    lo, hi = boot_ci(d)
    return dict(n=int(len(d)), mean_before=float(np.mean(before)), mean_after=float(np.mean(after)),
                mean_delta=float(d.mean()), ci95=[lo, hi], median_delta=float(np.median(d)),
                frac_improved=float((d > eps).mean()), frac_worsened=float((d < -eps).mean()),
                frac_unchanged=float((np.abs(d) <= eps).mean()), std_delta=float(d.std()))


def fmt_summary(s, eps, title="before -> after"):
    return (f"{title}   (n={s['n']})\n"
            f"  mean score before : {s['mean_before']:.3f}\n"
            f"  mean score after  : {s['mean_after']:.3f}\n"
            f"  mean delta        : {s['mean_delta']:+.3f}   95% CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]"
            f"   median {s['median_delta']:+.3f}\n"
            f"  improved (delta>{eps:g}) : {100 * s['frac_improved']:.1f}%   "
            f"worsened (delta<-{eps:g}) : {100 * s['frac_worsened']:.1f}%   unchanged: {100 * s['frac_unchanged']:.1f}%")


# ----------------------------------------------------------------------------------------
# identity (optional)
# ----------------------------------------------------------------------------------------
class Identity:
    def __init__(self, device):
        from train.losses import try_identity
        self.net = try_identity(device)
        if self.net is None:
            sys.exit("[beauty] --identity needs facenet-pytorch:  pip install --no-deps facenet-pytorch   "
                     "(first use downloads the VGGFace2 weights, ~100 MB)")
        self.device = device

    @torch.no_grad()
    def embed(self, rgb256_list):
        a = np.stack([cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA) for im in rgb256_list]).astype(np.float32)
        x = torch.from_numpy((a - 127.5) / 128.0).permute(0, 3, 1, 2).to(self.device)     # facenet's standardisation
        return torch.nn.functional.normalize(self.net(x), dim=1).cpu()


# ----------------------------------------------------------------------------------------
# core
# ----------------------------------------------------------------------------------------
class Evaluator:
    def __init__(self, args):
        from train.device import get_device
        self.args = args
        self.device = get_device(args.device)
        self.scorer = BeautyScorer(self.device, args.weights)
        self.fb = FaceBox() if args.crop == "face" else None
        self.ident = Identity(self.device) if args.identity else None
        print(f"[beauty] device={self.device}  crop={args.crop}  jitter={args.jitter}  identity={'on' if self.ident else 'off'}")

    def reference_box(self, bgr):
        if self.args.crop == "full":
            return (0.0, 0.0, 1.0)
        return self.fb.box(bgr)

    def crops(self, bgr, box):
        """list of RGB256 crops: [centre, jitter1..k] (identical boxes for every image of the same stem)."""
        if self.args.crop == "full":
            return [full256(bgr)], 0.0
        c, oob = crop256(bgr, box)
        out = [c]
        for jb in jitter_boxes(box, self.args.jitter, self.args.seed):
            out.append(crop256(bgr, jb)[0])
        return out, oob

    def score_image(self, bgr, box):
        cs, oob = self.crops(bgr, box)
        sc = self.scorer.score_rgb256(cs)
        emb = self.ident.embed(cs[:1]) if self.ident else None
        return float(np.mean(sc)), float(np.std(sc)) if len(sc) > 1 else 0.0, oob, emb, cs[0]

    def run_pairs(self, pairs, save_crops=None):
        rows, skipped = [], []
        for i, pr in enumerate(pairs):
            b, a = load_side(pr["before"]), load_side(pr["after"])
            if b is None or a is None:
                skipped.append((pr["stem"], "unreadable image / odd composite width"))
                continue
            if b.shape[:2] != a.shape[:2]:
                skipped.append((pr["stem"], f"size differs before {b.shape[:2]} vs after {a.shape[:2]} "
                                            "(same crop box would not be the same face region)"))
                continue
            box = self.reference_box(b)
            if box is None:
                skipped.append((pr["stem"], "no face found in the BEFORE image"))
                continue
            sb, jb, oob, eb, cb = self.score_image(b, box)
            sa, ja, _, ea, ca = self.score_image(a, box)
            row = dict(stem=pr["stem"], before=str(pr["before"][1]), after=str(pr["after"][1]),
                       score_before=sb, score_after=sa, delta=sa - sb, jitter_std_before=jb,
                       crop_out_of_frame=oob)
            if self.ident:
                row["identity_sim"] = float((eb * ea).sum())
            rows.append(row)
            if save_crops is not None:
                save_crops.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.hstack([cb, ca])).save(save_crops / f"{pr['stem']}.jpg", quality=92)
            print(f"[{i + 1}/{len(pairs)}] {pr['stem'][:48]:48s} {sb:.3f} -> {sa:.3f}  ({sa - sb:+.3f})", flush=True)
        return rows, skipped

    def run_passes(self, dirs):
        maps = [plain_dir_map(d) for d in dirs]
        common = sorted(set.intersection(*[set(m) for m in maps]))
        if not common:
            sys.exit("[beauty] no stems common to all --passes folders. stems per folder (first 3): "
                     + " | ".join(str(sorted(m)[:3]) for m in maps))
        for k, m in enumerate(maps):
            if len(m) != len(common):
                print(f"[beauty] note: folder #{k} has {len(m)} images, {len(common)} are common to all and used")
        rows, skipped = [], []
        for i, stem in enumerate(common):
            imgs = [read_bgr(m[stem]) for m in maps]
            if any(im is None for im in imgs):
                skipped.append((stem, "unreadable image"))
                continue
            if any(im.shape[:2] != imgs[0].shape[:2] for im in imgs):
                skipped.append((stem, "image sizes differ between passes"))
                continue
            box = self.reference_box(imgs[0])
            if box is None:
                skipped.append((stem, "no face found in pass 0 image"))
                continue
            res = [self.score_image(im, box) for im in imgs]
            row = dict(stem=stem, crop_out_of_frame=res[0][2])
            for k, r in enumerate(res):
                row[f"score_p{k}"] = r[0]
            if self.ident:
                for k in range(1, len(res)):
                    row[f"id_sim_p{k}_vs_p0"] = float((res[0][3] * res[k][3]).sum())
            rows.append(row)
            print(f"[{i + 1}/{len(common)}] {stem[:40]:40s} " + " ".join(f"{r[0]:.2f}" for r in res), flush=True)
        return rows, skipped


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel opens Korean names correctly
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("mode (choose one)")
    g.add_argument("--infer-dir", help="folder written by train/infer.py (mode a)")
    g.add_argument("--input", help="with --infer-dir: folder with the ORIGINAL photos (else the left half of the "
                                   "before_after composites is used)")
    g.add_argument("--which", default="auto", choices=["auto", "fullres", "pasted"],
                   help="which infer output to score: <stem>_fullres.png (geometry only) or <stem>_pasted.png")
    g.add_argument("--before", help="folder of 'before' images (mode b)")
    g.add_argument("--after", help="folder of 'after' images (mode b)")
    g.add_argument("--passes", nargs="+", help="DIR0 (originals) DIR1 ... DIRN (output of pass 1..N) (mode c)")
    ap.add_argument("--out-dir", default="beauty_eval_out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--weights", default=None, help="path to resnet18_py3.pth (default: auto-download + cache)")
    ap.add_argument("--crop", default="face", choices=["face", "full"],
                    help="face: SCUT-style face crop from the BEFORE image's landmarks (default). "
                         "full: whole photo, shorter side->256, centre square (authors' transform; only fair for already-tight faces)")
    ap.add_argument("--jitter", type=int, default=0,
                    help="also score K randomly shifted/scaled crops (same for before/after) and average; "
                         "reports the per-image std = scorer noise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--identity", action="store_true",
                    help="also report facenet (VGGFace2) cosine similarity before vs after. Needs: pip install --no-deps facenet-pytorch")
    ap.add_argument("--eps", type=float, default=0.0, help="|delta|<=eps counts as unchanged (default 0)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-crops", action="store_true", help="save the scored before|after crops to <out-dir>/crops (check the crop!)")
    args = ap.parse_args()

    modes = [bool(args.infer_dir), bool(args.before or args.after), bool(args.passes)]
    if sum(modes) != 1:
        ap.error("choose exactly one of: --infer-dir | --before + --after | --passes")
    if (args.before or args.after) and not (args.before and args.after):
        ap.error("--before and --after go together")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    ev = Evaluator(args)
    lines, summary = [], {}
    try:
        if args.passes:
            if len(args.passes) < 2:
                ap.error("--passes needs at least 2 folders (originals + 1 pass)")
            rows, skipped = ev.run_passes(args.passes)
            if not rows:
                sys.exit("[beauty] nothing scored")
            n_p = len(args.passes)
            S = np.array([[r[f"score_p{k}"] for k in range(n_p)] for r in rows])
            lines.append(f"recursive passes, n={len(rows)} images (pass 0 = {args.passes[0]})")
            lines.append(f"{'pass':>5} {'mean':>7} {'d vs p0':>8} {'95% CI':>17} {'d vs prev':>10} {'%improved vs p0':>16}" +
                         (f" {'id_sim vs p0':>13}" if args.identity else ""))
            summary["passes"] = []
            for k in range(n_p):
                d0 = S[:, k] - S[:, 0]
                dp = S[:, k] - S[:, max(k - 1, 0)]
                lo, hi = boot_ci(d0)
                ids = ""
                if args.identity and k > 0:
                    ids = f" {np.mean([r[f'id_sim_p{k}_vs_p0'] for r in rows]):13.3f}"
                lines.append(f"{k:>5} {S[:, k].mean():7.3f} {d0.mean():+8.3f} [{lo:+6.3f},{hi:+6.3f}] "
                             f"{dp.mean():+10.3f} {100 * (d0 > args.eps).mean():15.1f}%" + ids)
                summary["passes"].append(dict(pass_=k, mean=float(S[:, k].mean()), delta_vs_p0=float(d0.mean()),
                                              ci95=[lo, hi], delta_vs_prev=float(dp.mean()),
                                              frac_improved_vs_p0=float((d0 > args.eps).mean())))
            best = int(np.argmax(S.mean(0)))
            lines.append(f"best mean pass: {best} ({S[:, best].mean():.3f}); per-image best pass: mean {S.argmax(1).mean():.2f}, "
                         f"{100 * (S.argmax(1) == 0).mean():.0f}% of images are best at pass 0 (i.e. never improved)")
        else:
            if args.infer_dir:
                pairs, skipped, which = pairs_infer_dir(args.infer_dir, args.input, args.which)
                lines.append(f"infer-dir {args.infer_dir}  scoring '{which}' outputs; before = "
                             f"{'--input ' + args.input if args.input else 'left half of before_after composite'}")
            else:
                pairs, skipped = pairs_before_after(args.before, args.after)
                lines.append(f"before={args.before}  after={args.after}")
            if args.limit:
                pairs = pairs[:args.limit]
            rows, skipped2 = ev.run_pairs(pairs, out / "crops" if args.save_crops else None)
            skipped += skipped2
            if not rows:
                for s in skipped[:10]:
                    print("skip", s)
                sys.exit("[beauty] nothing scored")
            sb = [r["score_before"] for r in rows]
            sa = [r["score_after"] for r in rows]
            s = summarize(sb, sa, args.eps)
            summary["pairs"] = s
            lines.append(fmt_summary(s, args.eps))
            if args.identity:
                ids = np.array([r["identity_sim"] for r in rows])
                summary["identity"] = dict(mean=float(ids.mean()), min=float(ids.min()))
                lines.append(f"  identity cosine (facenet, before vs after): mean {ids.mean():.3f}  min {ids.min():.3f}")
            if args.jitter:
                js = float(np.mean([r["jitter_std_before"] for r in rows]))
                summary["jitter_std"] = js
                lines.append(f"  scorer noise under +-3% shift / +-5% scale crop jitter: mean per-image std {js:.3f} "
                             f"(compare with |delta|)")
        if skipped:
            lines.append(f"skipped {len(skipped)}: " + "; ".join(f"{a} ({b})" for a, b in skipped[:8]) +
                         (" ..." if len(skipped) > 8 else ""))
        lines.append("Note: scorer = SCUT-FBP5500 ResNet-18 (MAE ~0.25 on its own test set); trust means over many images, not single deltas.")
        write_csv(out / "beauty_per_image.csv", rows)
        (out / "beauty_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "beauty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n" + "\n".join(lines))
        print(f"\n[beauty] wrote {out / 'beauty_per_image.csv'}, beauty_summary.txt/json")
    finally:
        if ev.fb:
            ev.fb.close()


if __name__ == "__main__":
    main()
