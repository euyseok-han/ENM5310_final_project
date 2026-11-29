#!/usr/bin/env python3
"""Pick N front-facing CelebA-HQ images with DISTINCT identities and symlink/copy them to a folder.

Needs (all from the official CelebA / CelebAMask-HQ downloads):
  --hq-dir      folder with CelebA-HQ jpgs (CelebAMask-HQ/CelebA-HQ-img/0.jpg ... 29999.jpg)
  --mapping     CelebA-HQ-to-CelebA-mapping.txt  (header 'idx orig_idx orig_file')
  --identity    identity_CelebA.txt  (lines 'NNNNNN.jpg identity_id', from the CelebA Anno files)
Output: <out>/<hq_idx>.jpg plus <out>/identity_map.txt ('<hq_idx>.jpg identity_id') usable as
  generate_dataset.py --identity-map <out>/identity_map.txt

Frontal filter: MediaPipe yaw ratio (|yaw| <= --max-yaw) and exactly one face. One image per identity
(first frontal one after a seeded shuffle). If fewer than N identities qualify, you get fewer.
"""
import argparse
import os
import random
import shutil

import cv2

from fdlib.landmarks import FaceMesh, yaw_ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq-dir", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--max-yaw", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink")
    a = ap.parse_args()

    ident = {}
    for line in open(a.identity):
        p = line.split()
        if len(p) >= 2:
            ident[p[0]] = p[1]
    items = []
    with open(a.mapping) as f:
        header = f.readline().split()
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            hq_idx, orig_file = p[0], p[2]
            if orig_file in ident:
                items.append((hq_idx, ident[orig_file]))
    random.Random(a.seed).shuffle(items)
    os.makedirs(a.out, exist_ok=True)
    mesh = FaceMesh()
    used, kept, tried = set(), [], 0
    for hq_idx, iid in items:
        if iid in used:
            continue
        src = os.path.join(a.hq_dir, f"{hq_idx}.jpg")
        img = cv2.imread(src)
        tried += 1
        if img is None:
            continue
        faces = mesh.detect(img)
        if len(faces) != 1 or abs(yaw_ratio(faces[0])) > a.max_yaw:
            continue
        dst = os.path.join(a.out, f"{hq_idx}.jpg")
        if a.copy:
            shutil.copy(src, dst)
        elif not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
        used.add(iid)
        kept.append((f"{hq_idx}.jpg", iid))
        if len(kept) >= a.n:
            break
    mesh.close()
    with open(os.path.join(a.out, "identity_map.txt"), "w") as f:
        for fn, iid in kept:
            f.write(f"{fn} {iid}\n")
    print(f"kept {len(kept)} images with distinct identities (checked {tried}); map -> {a.out}/identity_map.txt")


if __name__ == "__main__":
    main()
