#!/usr/bin/env python3
"""Add / recompute a `split` column in manifest.csv, splitting BY IDENTITY (no identity leaks).

  python split_manifest.py out/manifest.csv --ratios 0.8 0.1 0.1 --seed 0
"""
import argparse
import csv
from collections import Counter

from fdlib.split import assign_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sp = assign_splits([r["identity_id"] for r in rows], a.ratios, a.seed)
    for r in rows:
        r["split"] = sp[r["identity_id"]]
    with open(a.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("samples per split:", dict(Counter(r["split"] for r in rows)))
    print("identities per split:", dict(Counter(sp.values())))


if __name__ == "__main__":
    main()
