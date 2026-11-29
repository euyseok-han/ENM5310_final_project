#!/usr/bin/env python3
"""Generate (x = distorted, y = ground truth) face pairs for the beautification U-Net project.

  python generate_dataset.py --input celeb_images/ --output dataset/ -k 5 --size 512 --workers 8

For every GT headshot: detect 478 MediaPipe landmarks, align/crop, then write K distorted variants
(+ identity pairs x~=y for ~id_fraction of all pairs), per-sample JSON (params, landmarks of x and y),
optional dense restoration flow (.npy), and a manifest.csv with identity ids and a by-identity split.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

from tqdm import tqdm

from fdlib import distortions as D
from fdlib import pipeline as PL
from fdlib.landmarks import GROUPS, ensure_model
from fdlib.split import assign_splits

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ["sample_id", "gt_id", "identity_id", "kind", "k", "x_path", "y_path", "meta_path",
          "flow_path", "active", "severity", "split"]


def list_images(root):
    out = []
    for dp, _, fns in os.walk(root, followlinks=True):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in EXTS:
                out.append(os.path.join(dp, fn))
    return sorted(out)


def load_identity_map(path):
    """Lines 'filename identity' (CelebA identity_CelebA.txt) or CSV 'filename,identity'."""
    m = {}
    with open(path) as f:
        for line in f:
            parts = line.replace(",", " ").split()
            if len(parts) >= 2 and not line.startswith("#"):
                m[parts[0]] = parts[1]
                m[os.path.splitext(parts[0])[0]] = parts[1]
    return m


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="dir with celeb GT images (searched recursively)")
    ap.add_argument("--output", required=True)
    ap.add_argument("-k", "--k", type=int, default=5, help="distorted variants per GT image")
    ap.add_argument("--id-fraction", type=float, default=0.10,
                    help="fraction of ALL pairs that are identity pairs (x=y, no geometric change)")
    ap.add_argument("--size", type=int, default=512, help="output crop size (square)")
    ap.add_argument("--supersample", type=int, default=2,
                    help="warp at size*N then INTER_AREA downscale (reduces resampling softness)")
    ap.add_argument("--eye-dist", type=float, default=0.25, help="inter-iris distance / crop size after alignment")
    ap.add_argument("--eye-y", type=float, default=0.40, help="eye-midpoint height / crop size")
    ap.add_argument("--max-yaw", type=float, default=0.30, help="skip if |yaw ratio| above (0 = frontal)")
    ap.add_argument("--max-pad", type=float, default=0.15, help="skip if crop leaves the image by more than this fraction")
    ap.add_argument("--severity", default="mixed",
                    help="low|mild|medium|high|mixed|<float>. low/mild≈이전 기본 강도, mixed=×U[0.65,1.40]")
    ap.add_argument("--p-scale", type=float, default=1.0, help="multiplier for all distortion probabilities")
    ap.add_argument("--min-active", type=int, default=2, help="minimum number of distortions per distorted sample")
    ap.add_argument("--max-active", type=int, default=6, help="maximum number of distortions per distorted sample")
    ap.add_argument("--spec", default=None,
                    help="JSON file overriding DEFAULT_SPEC, or the preset name 'mild' (older 11-type milder spec)")
    ap.add_argument("--fh-factor", type=float, default=0.5, help="hairline extrapolation (x glabella->oval-top)")
    ap.add_argument("--min-jac", type=float, default=0.5, help="min Jacobian determinant; field is shrunk if violated")
    ap.add_argument("--interp", choices=["lanczos4", "cubic"], default="lanczos4")
    g = ap.add_argument_group("blur / resampling-shortcut handling")
    g.add_argument("--gt-resample", dest="gt_resample", action="store_true", default=True,
                   help="(Option A, default on) GT also gets a tiny random sub-pixel face-region remap")
    g.add_argument("--no-gt-resample", dest="gt_resample", action="store_false")
    g.add_argument("--gt-jitter-px", type=float, default=0.5, help="std (output px) of the GT/identity jitter field")
    g.add_argument("--degrade", dest="degrade", action="store_true", default=True,
                   help="(Option B, default on) random blur/sharpen/noise/JPEG on x only")
    g.add_argument("--no-degrade", dest="degrade", action="store_false")
    g.add_argument("--degrade-strength", type=float, default=1.0)
    ap.add_argument("--format", choices=["png", "jpg"], default="png")
    ap.add_argument("--save-flow", action="store_true", help="save restoration flow d (y(p)=x(p+d(p))) as float16 .npy")
    ap.add_argument("--flow-res", type=int, default=128, help="saved flow resolution (values stay in OUTPUT pixels)")
    ap.add_argument("--identity-map", default=None, help="file 'filename identity_id' (e.g. CelebA identity_CelebA.txt)")
    ap.add_argument("--identity-from", choices=["auto", "stem", "parent"], default="auto",
                    help="auto: parent folder name if images are in subfolders, else each file = own identity")
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"),
                    help="by-identity split ratios written to manifest (use 0 0 0 to disable)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="only first N images (debug)")
    ap.add_argument("--resume", action="store_true", help="skip GT ids already in manifest.csv")
    ap.add_argument("--model", default=None, help="path to face_landmarker.task (auto-downloaded if missing)")
    return ap


def main():
    a = build_parser().parse_args()
    imgs = list_images(a.input)
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        sys.exit("no images found")
    for sub in ["gt", "x", "meta"] + (["flow"] if a.save_flow else []):
        os.makedirs(os.path.join(a.output, sub), exist_ok=True)

    if a.spec in ("mild", "legacy"):
        spec = D.MILD_SPEC
    elif a.spec:
        loaded = json.load(open(a.spec))
        merged = {k: dict(v) for k, v in D.DEFAULT_SPEC.items()}
        for k, v in loaded.items():
            merged.setdefault(k, {}).update(v)
        spec = merged
    else:
        spec = None
    cfg = dict(vars(a), out=a.output, spec=spec, grid=a.size // 2)
    cfg["spec"] = spec or D.DEFAULT_SPEC
    model = ensure_model(a.model)

    idmap = load_identity_map(a.identity_map) if a.identity_map else None
    rel_dirs = {os.path.dirname(os.path.relpath(p, a.input)) for p in imgs}
    use_parent = a.identity_from == "parent" or (a.identity_from == "auto" and rel_dirs != {""})
    jobs, seen = [], set()
    for gi, p in enumerate(imgs):
        stem = os.path.splitext(os.path.basename(p))[0]
        gt_id = stem if stem not in seen else f"{stem}_{gi}"
        seen.add(gt_id)
        if idmap is not None:
            ident = idmap.get(os.path.basename(p), idmap.get(stem, f"unk_{gt_id}"))
        elif use_parent:
            ident = os.path.basename(os.path.dirname(p))
        else:
            ident = stem
        jobs.append((gi, p, gt_id, str(ident)))

    mpath = os.path.join(a.output, "manifest.csv")
    done_gt, rows = set(), []
    if a.resume and os.path.exists(mpath):
        rows = list(csv.DictReader(open(mpath)))
        done_gt = {r["gt_id"] for r in rows}
        jobs = [j for j in jobs if j[2] not in done_gt]
        print(f"resume: {len(done_gt)} GT already done, {len(jobs)} remaining")
    json.dump(dict(landmark_groups=GROUPS, args={k: v for k, v in vars(a).items()}, spec=cfg["spec"]),
              open(os.path.join(a.output, "config.json"), "w"), indent=1)

    skipped = []
    t0 = time.time()
    PL.set_cfg(cfg)
    workers = max(1, min(a.workers, len(jobs)))
    if workers == 1:
        PL.init_worker(model)
        it = map(PL.process_one, jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(workers, initializer=PL.init_worker_cfg, initargs=(model, cfg))
        it = pool.imap_unordered(PL.process_one, jobs, chunksize=2)
    with open(os.path.join(a.output, "manifest_partial.csv"), "w", newline="") as pf:
        pw = csv.DictWriter(pf, fieldnames=FIELDS)
        pw.writeheader()
        for r, sk in tqdm(it, total=len(jobs), desc="GT images", unit="img"):
            rows.extend(r)
            pw.writerows(r)
            if sk:
                skipped.append(sk)
    if pool:
        pool.close(); pool.join()
    else:
        PL._MESH.close()

    rows.sort(key=lambda r: r["sample_id"])
    if sum(a.split) > 0:
        sp = assign_splits([r["identity_id"] for r in rows], a.split, a.seed)
        for r in rows:
            r["split"] = sp[r["identity_id"]]
    with open(mpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.remove(os.path.join(a.output, "manifest_partial.csv"))
    sk_path = os.path.join(a.output, "skipped.csv")
    new_file = not (a.resume and os.path.exists(sk_path))
    with open(sk_path, "w" if new_file else "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["path", "reason"])
        w.writerows(skipped)
    from collections import Counter
    n_gt = len({r["gt_id"] for r in rows})
    print(f"\ndone in {time.time()-t0:.1f}s: {len(rows)} pairs from {n_gt} GT images "
          f"({sum(r['kind']=='identity' for r in rows)} identity pairs); skipped {len(skipped)}: "
          f"{dict(Counter(s[1] for s in skipped))}")
    print(f"manifest: {mpath}   skip log: {os.path.join(a.output, 'skipped.csv')}")


if __name__ == "__main__":
    main()
