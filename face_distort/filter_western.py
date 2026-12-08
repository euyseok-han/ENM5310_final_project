#!/usr/bin/env python3
"""v8.4m: keep only Western (FairFace "White") faces from a GT folder.

CelebA / CelebAMask-HQ has no race/ethnicity label (only Male, Pale_Skin, ...), so
select_celebahq_subset.py cannot do this. Run it AFTER select_celebahq_subset.py:

  python face_distort\\filter_western.py --input dataset\\gt_faces\\celeb_male_all \\
      --out dataset\\gt_faces\\celeb_male_8k --copy

Classifier: FairFace ResNet-34, 7 classes (Karkkainen & Joo, WACV 2021, CC BY 4.0),
res34_fair_align_multi_7_20190809.pt (auto-downloaded to face_distort/models/ on first run,
85 MB, sha256 37f2e74c...). Face crop: MediaPipe iris-aligned square (approximates FairFace's
dlib chip, padding 0.25), averaged with its mirror.

Default keep rule: P(White) >= --min-prob (0.50). --keep adds classes
(e.g. --keep White Middle_Eastern). It is a statistical classifier on apparent appearance,
not ground truth: it makes mistakes, especially on yaw / unusual lighting. Spot-check
race_report.csv (sorted lowest P first) before generating data.

Copies (or symlinks) kept images plus filtered identity_map.txt / gender_map.txt /
yaw_map.txt from --input, and writes race_report.csv for every input image.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from fdlib.landmarks import FaceMesh, alignment_matrix  # noqa: E402

RACES = ["White", "Black", "Latino_Hispanic", "East_Asian", "Southeast_Asian", "Indian", "Middle_Eastern"]
WEIGHTS_NAME = "res34_fair_align_multi_7_20190809.pt"
WEIGHTS_URL = ("https://drive.usercontent.google.com/download?"
               "id=11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB&export=download&confirm=t")
WEIGHTS_SHA256 = "37f2e74c0e7da196f8edd7dae0c88cffdbef7923beebebcc27381f0ad0fdb2c1"
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ensure_weights(path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"downloading FairFace weights -> {path}")
    tmp = path + ".part"
    urllib.request.urlretrieve(WEIGHTS_URL, tmp)
    h = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
    if h != WEIGHTS_SHA256:
        os.remove(tmp)
        raise SystemExit(f"FairFace download sha256 mismatch ({h}). Download {WEIGHTS_NAME} manually from "
                         "https://github.com/dchen236/FairFace and pass --weights.")
    os.replace(tmp, path)
    return path


def load_model(path, device):
    import torch
    import torchvision
    m = torchvision.models.resnet34()
    m.fc = torch.nn.Linear(512, 18)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval().to(device)


def face_chip(img, lm, size=224):
    """Iris-aligned square crop roughly matching FairFace dlib chips (padding 0.25)."""
    M, _ = alignment_matrix(lm, size, eye_dist=0.30, eye_y=0.42)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)


def race_probs(model, chip_bgr, device):
    import torch
    rgb = cv2.cvtColor(chip_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - MEAN) / STD
    x = np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2).copy()
    with torch.no_grad():
        out = model(torch.from_numpy(x).to(device))[:, :7]
        p = torch.softmax(out, dim=1).mean(0).cpu().numpy()
    return p


def read_map(path):
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 2:
                    out[p[0]] = " ".join(p[1:])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="GT folder (e.g. select_celebahq_subset.py --out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", nargs="+", default=["White"], choices=RACES,
                    help="FairFace classes counted as Western (default: White)")
    ap.add_argument("--min-prob", type=float, default=0.50, help="keep if summed P(--keep) >= this")
    ap.add_argument("-n", type=int, default=0, help="stop after keeping N (0 = all)")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink (use on Windows)")
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", WEIGHTS_NAME))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="only write race_report.csv")
    a = ap.parse_args()

    import torch
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model = load_model(ensure_weights(a.weights), dev)
    keep_idx = [RACES.index(k) for k in a.keep]
    files = sorted(f for f in os.listdir(a.input) if f.lower().endswith(EXTS))
    ident = read_map(os.path.join(a.input, "identity_map.txt"))
    gender = read_map(os.path.join(a.input, "gender_map.txt"))
    yaw = read_map(os.path.join(a.input, "yaw_map.txt"))
    os.makedirs(a.out, exist_ok=True)
    mesh = FaceMesh(num_faces=1)
    rows, kept = [], []
    for i, fn in enumerate(files):
        src = os.path.join(a.input, fn)
        img = cv2.imread(src)
        faces = mesh.detect(img) if img is not None else []
        if not faces:
            rows.append(dict(file=fn, status="no_face", p_keep="", top=""))
            continue
        p = race_probs(model, face_chip(img, faces[0]), dev)
        pk = float(p[keep_idx].sum())
        ok = pk >= a.min_prob
        rows.append(dict(file=fn, status="keep" if ok else "drop", p_keep=f"{pk:.3f}",
                         top=RACES[int(np.argmax(p))], **{r: f"{v:.3f}" for r, v in zip(RACES, p)}))
        if ok and (not a.n or len(kept) < a.n):
            kept.append(fn)
            if not a.dry_run:
                dst = os.path.join(a.out, fn)
                real = os.path.realpath(src)
                if a.copy:
                    shutil.copy(real, dst)
                elif not os.path.exists(dst):
                    os.symlink(real, dst)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(files)} checked, kept {len(kept)}")
        if a.n and len(kept) >= a.n:
            break
    mesh.close()
    rows.sort(key=lambda r: float(r["p_keep"] or -1))
    fields = ["file", "status", "p_keep", "top"] + RACES
    with open(os.path.join(a.out, "race_report.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    if not a.dry_run:
        for name, m in (("identity_map.txt", ident), ("gender_map.txt", gender), ("yaw_map.txt", yaw)):
            if m:
                with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
                    for fn in kept:
                        if fn in m:
                            f.write(f"{fn} {m[fn]}\n")
    n_ok = sum(r["status"] == "keep" for r in rows)
    n_nf = sum(r["status"] == "no_face" for r in rows)
    print(f"checked {len(rows)}: keep-rule pass {n_ok}, drop {len(rows) - n_ok - n_nf}, no face {n_nf}; "
          f"{'(dry run) ' if a.dry_run else ''}kept {len(kept)} -> {a.out}  (report: race_report.csv)")


if __name__ == "__main__":
    main()
