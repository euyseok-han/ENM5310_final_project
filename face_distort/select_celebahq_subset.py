#!/usr/bin/env python3
"""Pick N front-facing CelebA-HQ images with DISTINCT identities and symlink/copy them to a folder.

Needs (all from the official CelebA / CelebAMask-HQ downloads):
  --hq-dir      folder with CelebA-HQ jpgs (CelebAMask-HQ/CelebA-HQ-img/0.jpg ... 29999.jpg)
  --mapping     CelebA-HQ-to-CelebA-mapping.txt  (header 'idx orig_idx orig_file')
  --identity    identity_CelebA.txt  (lines 'NNNNNN.jpg identity_id', from the CelebA Anno files)
  --attr-file   CelebAMask-HQ-attribute-anno.txt or list_attr_celeba.txt (auto-detected if omitted)
Output: <out>/<hq_idx>.jpg plus <out>/identity_map.txt ('<hq_idx>.jpg identity_id') usable as
  generate_dataset.py --identity-map <out>/identity_map.txt
and <out>/gender_map.txt ('<hq_idx>.jpg female|male') when an attribute file is available.

Frontal filter: MediaPipe yaw ratio (|yaw| <= --max-yaw) and exactly one face. One image per identity
(first frontal one after a seeded shuffle). If fewer than N identities qualify, you get fewer.

Examples:
  python select_celebahq_subset.py --hq-dir CelebA-HQ-img --mapping CelebA-HQ-to-CelebA-mapping.txt \\
      --identity identity_CelebA.txt --gender female --attractive --out celeb_female_2k -n 2000 --copy
"""
import argparse
import os
import random
import shutil

import cv2

from fdlib.attributes import find_attr_file, gender_of, load_attr_file, lookup
from fdlib.landmarks import FaceMesh, yaw_ratio
from fdlib import pose3d


def _load_identity(path):
    ident = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and not line.startswith("#"):
                ident[p[0]] = p[1]
    return ident


def _load_mapping(path, ident):
    items = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().split()
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            hq_idx, orig_file = p[0], p[2]
            if ident is None:
                items.append((hq_idx, orig_file, f"hq{hq_idx}"))
            elif orig_file in ident:
                items.append((hq_idx, orig_file, ident[orig_file]))
    return items


def _passes_attrs(rec, gender, attractive, no_glasses, no_hat):
    if rec is None:
        # cannot enforce attribute filters without a record
        return gender == "all"
    if gender in ("male", "female") and gender_of(rec) != gender:
        return False
    if attractive and rec.get("Attractive", 1) != 1:
        return False
    if no_glasses and rec.get("Eyeglasses", -1) == 1:
        return False
    if no_hat and rec.get("Wearing_Hat", -1) == 1:
        return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hq-dir", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--identity", default=None,
                    help="identity_CelebA.txt (optional; without it every image is its own identity)")
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=1000,
                    help="how many images to keep (e.g. 8000). Recommend 5k-10k celeb GT per gender.")
    ap.add_argument("--max-per-identity", type=int, default=1,
                    help="max images kept per identity (default 1). "
                         "If unique IDs cannot fill --n 8000, use 2 (more photos of the same person).")
    ap.add_argument("--max-yaw", type=float, default=0.15,
                    help="legacy yaw ratio (0.15 ~ 6 deg, 0.30 ~ 11 deg). Ignored if --yaw-deg is given.")
    ap.add_argument("--yaw-deg", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                    help="update10: keep |yaw| in [MIN, MAX] degrees (3D symmetry-plane estimate), "
                         "e.g. --yaw-deg 10 45 for a turned-head subset. Also writes yaw_map.txt.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all",
                    help="filter by CelebA Male attribute (requires --attr-file or auto-detect)")
    ap.add_argument("--attr-file", default=None,
                    help="CelebAMask-HQ\\CelebAMask-HQ-attribute-anno.txt or list_attr_celeba.txt "
                         "(the file lives inside the CelebAMask-HQ folder)")
    ap.add_argument("--attractive", action="store_true",
                    help="keep only Attractive=+1")
    ap.add_argument("--no-eyeglasses", action="store_true")
    ap.add_argument("--no-hat", action="store_true")
    ap.add_argument("--count-only", action="store_true",
                    help="v8.4m: print how many images / identities pass the attribute filter and exit "
                         "(no face detection; run before a long male selection)")
    a = ap.parse_args()

    if a.identity:
        ident = _load_identity(a.identity)
    else:
        ident = None
        print("WARNING: no --identity; each image treated as a distinct identity "
              "(same celeb may appear multiple times / across splits)")
    items = _load_mapping(a.mapping, ident)

    attr_path = find_attr_file(a.attr_file, a.hq_dir, os.path.dirname(a.mapping),
                               os.path.dirname(a.identity) if a.identity else None, a.out)
    table = None
    if attr_path:
        print(f"attr file: {attr_path}")
        _, table = load_attr_file(attr_path)
    elif a.gender in ("male", "female") or a.attractive or a.no_eyeglasses or a.no_hat:
        raise SystemExit("need --attr-file (or place CelebAMask-HQ-attribute-anno.txt / "
                         "list_attr_celeba.txt next to --hq-dir) for gender/attr filters")

    if table is not None:
        before = len(items)
        kept_items = []
        for hq_idx, orig_file, iid in items:
            rec = lookup(table, f"{hq_idx}.jpg") or lookup(table, orig_file)
            if _passes_attrs(rec, a.gender, a.attractive, a.no_eyeglasses, a.no_hat):
                kept_items.append((hq_idx, orig_file, iid, gender_of(rec) or ""))
        items = kept_items
        print(f"attribute filter ({a.gender}"
              f"{', attractive' if a.attractive else ''}"
              f"{', no-eyeglasses' if a.no_eyeglasses else ''}"
              f"{', no-hat' if a.no_hat else ''}): {len(items)}/{before} HQ images")
    else:
        items = [(hq_idx, orig_file, iid, "") for hq_idx, orig_file, iid in items]

    if a.count_only:
        n_ids = len({it[2] for it in items})
        print(f"count-only: {len(items)} images, {n_ids} identities pass the attribute filter "
              f"(frontal/yaw detection usually keeps ~40% of images for frontal; "
              f"max-per-identity={a.max_per_identity})")
        return
    from collections import defaultdict
    random.Random(a.seed).shuffle(items)
    os.makedirs(a.out, exist_ok=True)
    mesh = FaceMesh(with_pose=bool(a.yaw_deg))
    yaws = {}
    used, kept, tried = defaultdict(int), [], 0
    max_per = max(1, int(a.max_per_identity))
    for hq_idx, orig_file, iid, gender in items:
        if used[iid] >= max_per:
            continue
        src = os.path.join(a.hq_dir, f"{hq_idx}.jpg")
        img = cv2.imread(src)
        tried += 1
        if img is None:
            continue
        yaw_deg = None
        if a.yaw_deg:
            f3 = mesh.detect3d(img)
            if len(f3) != 1:
                continue
            yaw_deg = pose3d.symmetry_frame(f3[0]["pts"])["yaw_deg"]
            if not (a.yaw_deg[0] <= abs(yaw_deg) <= a.yaw_deg[1]):
                continue
        else:
            faces = mesh.detect(img)
            if len(faces) != 1 or abs(yaw_ratio(faces[0])) > a.max_yaw:
                continue
        dst = os.path.join(a.out, f"{hq_idx}.jpg")
        if a.copy:
            shutil.copy(src, dst)
        elif not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
        used[iid] += 1
        kept.append((f"{hq_idx}.jpg", iid, gender))
        if yaw_deg is not None:
            yaws[f"{hq_idx}.jpg"] = yaw_deg
        if len(kept) >= a.n:
            break
    mesh.close()
    if yaws:
        with open(os.path.join(a.out, "yaw_map.txt"), "w", encoding="utf-8") as f:
            for fn, y in yaws.items():
                f.write(f"{fn} {y:.2f}\n")
    with open(os.path.join(a.out, "identity_map.txt"), "w", encoding="utf-8") as f:
        for fn, iid, gender in kept:
            f.write(f"{fn} {iid}\n")
    with open(os.path.join(a.out, "gender_map.txt"), "w", encoding="utf-8") as f:
        for fn, iid, gender in kept:
            if gender:
                f.write(f"{fn} {gender}\n")
    n_f = sum(1 for *_, g in kept if g == "female")
    n_m = sum(1 for *_, g in kept if g == "male")
    n_ids = len({iid for _, iid, _ in kept})
    print(f"kept {len(kept)} images ({n_ids} identities, max-per-identity={max_per}; "
          f"female={n_f}, male={n_m}; checked {tried}); "
          f"map -> {a.out}/identity_map.txt")
    if len(kept) < a.n:
        print(f"WARNING: only filled {len(kept)}/{a.n}. Try --max-per-identity 2, "
              f"a looser --max-yaw (e.g. 0.25), or drop --attractive.")


if __name__ == "__main__":
    main()
