#!/usr/bin/env python3
"""Merge two or more face_distort datasets into one folder of pointers (no image copy).

  python merge_datasets.py --data dataset/dataset_female_3k_u9 dataset/dataset_female_yaw_u10 \\
      --out dataset/dataset_female_front_yaw

Writes <out>/manifest.csv with x/y/meta/flow paths relative to <out> (or absolute
if they don't share a drive). Existing train/val splits are kept, then identities
that are val in one source and train in another are moved to val so a person is
never in both. That can change combined-val membership; evaluate each source
alone when you want the original val numbers.

If identity_id is just the filename stem (the default when generate_dataset.py
was run without --identity-map), the same CelebA person can appear under two
ids and will not be caught. Pass --identity-map (CelebA identity_CelebA.txt
and/or each subset's identity_map.txt) to rematch them.

This does not invent profile data; a later profile set can be passed as one more
--data directory the same way.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from train.dataset import collect_rows, load_identity_map


def _rel_or_abs(out_dir, path):
    if not path:
        return path
    path = os.path.abspath(path)
    try:
        rel = os.path.relpath(path, out_dir)
        # don't write a path that escapes to another drive or is not shorter/clearer
        if not rel.startswith("..\\..\\..\\") and not rel.startswith("../../../"):
            return rel.replace("\\", "/")
        return rel.replace("\\", "/")
    except ValueError:
        return path  # different drives on Windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="dataset roots (each has manifest.csv)")
    ap.add_argument("--out", required=True, help="new folder; only manifest + reports are written")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all")
    ap.add_argument("--identity-map", nargs="*", default=None,
                    help="optional 'filename identity' files to unify ids across datasets")
    ap.add_argument("--no-leak-fix", action="store_true",
                    help="keep each source's splits as-is (may leak an identity into train+val)")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    maps = list(args.identity_map or [])
    # auto-discover identity_map.txt sitting in each dataset root
    for d in args.data:
        p = os.path.join(d, "identity_map.txt")
        if os.path.exists(p) and p not in maps:
            maps.append(p)

    rows, report = collect_rows(args.data, split="all", gender=args.gender,
                                identity_maps=maps or None, leak_fix=not args.no_leak_fix)

    # fieldnames: union, with stable order
    preferred = ["sample_id", "gt_id", "identity_id", "kind", "k", "x_path", "y_path",
                 "meta_path", "flow_path", "active", "severity", "split", "gender",
                 "severity_tier", "tier_scale", "yaw_deg", "source"]
    keys = []
    for r in rows:
        for k in r:
            if not k.startswith("_") and k not in keys:
                keys.append(k)
    fieldnames = [k for k in preferred if k in keys or k in ("source", "yaw_deg")] + \
                 [k for k in keys if k not in preferred]

    written = []
    for r in rows:
        w = {k: r.get(k, "") for k in fieldnames}
        w["source"] = r.get("_source", "")
        for k in ("x_path", "y_path", "meta_path", "flow_path"):
            if w.get(k):
                w[k] = _rel_or_abs(out, w[k])
        if w.get("yaw_deg") is None or w.get("yaw_deg") == "":
            w["yaw_deg"] = ""
        written.append(w)

    mpath = os.path.join(out, "manifest.csv")
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(written)

    n_train = sum(1 for r in written if r.get("split") == "train")
    n_val = sum(1 for r in written if r.get("split") == "val")
    n_test = sum(1 for r in written if r.get("split") == "test")
    by_src = {}
    for r in written:
        by_src.setdefault(r.get("source") or "?", {"train": 0, "val": 0, "test": 0, "other": 0})
        s = r.get("split") or "other"
        by_src[r.get("source") or "?"][s if s in ("train", "val", "test") else "other"] += 1

    info = dict(
        sources=[os.path.abspath(d) for d in args.data],
        out=out,
        n_rows=len(written),
        n_train=n_train, n_val=n_val, n_test=n_test,
        by_source=by_src,
        identity_maps=maps,
        leak_report=report,
        note=(
            "identity_id looks filename-based (one id per image). Same person in two "
            "datasets will not be caught unless you pass --identity-map."
            if report.get("filename_based_ids") else
            "identity ids look shared across images; leak-fix was applied."
        ),
    )
    with open(os.path.join(out, "merge_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"wrote {mpath}")
    print(f"  rows={len(written)} train={n_train} val={n_val} test={n_test}")
    print(f"  by source: {by_src}")
    print(f"  leaked identities={report.get('n_leaked_identities')} "
          f"rows moved to val/test={report.get('n_rows_moved_to_heldout')}")
    print(f"  {info['note']}")
    if report.get("filename_based_ids") and not maps:
        print("  tip: if both sets are CelebA-HQ, rerun with "
              "--identity-map path\\to\\identity_CelebA.txt "
              "(or each subset's identity_map.txt) so the same person can't be train+val.")


if __name__ == "__main__":
    main()
