#!/usr/bin/env python3
"""Apply train/infer.py repeatedly (output of pass k = input of pass k+1) and keep every pass in its own folder,
ready for  eval_beauty.py --passes.   Uses infer.py --full-res (geometry-only remap of the original photo).

  python face_distort\\train\\run_recursive.py --ckpt runs\\flow_female_front_u14\\best.pt --input infer_input ^
         --out-dir rec_u14 --passes 10 --strength 1.0 --device cuda --eval

Creates  rec_u14\\p01 ... rec_u14\\p10  (plain <stem>.png photos).  --eval then runs eval_beauty.py --passes
(infer_input rec_u14\\p01 ... p10) and writes rec_u14\\beauty\\.   Extra infer.py flags can be appended after  --  e.g.
  ... --passes 5 -- --no-refine --adapt
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="folder with the original photos (pass 0)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--eval", action="store_true", help="run eval_beauty.py --passes afterwards")
    ap.add_argument("--eval-args", nargs=argparse.REMAINDER, default=[],
                    help="(with --eval) extra eval_beauty.py flags, must be LAST, e.g. --eval-args --identity --jitter 4")
    args, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prev = Path(args.input)
    dirs = [prev]
    for k in range(1, args.passes + 1):
        raw = out / f"_raw_p{k:02d}"
        dst = out / f"p{k:02d}"
        if dst.exists() and any(dst.iterdir()):
            print(f"[rec] pass {k}: {dst} already exists, reusing")
            prev = dst
            dirs.append(dst)
            continue
        cmd = [sys.executable, str(HERE / "infer.py"), "--ckpt", args.ckpt, "--input", str(prev), "--out-dir", str(raw),
               "--strength", str(args.strength), "--full-res", "--device", args.device] + extra
        print(f"[rec] pass {k}/{args.passes}: {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(f"[rec] infer.py failed on pass {k}")
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in sorted(raw.glob("*_fullres.png")):
            if p.name.endswith("_full_before_after_fullres.png"):
                continue
            shutil.copy2(p, dst / (p.name[:-len("_fullres.png")] + ".png"))
            n += 1
        if n == 0:
            sys.exit(f"[rec] pass {k} produced no *_fullres.png (no face found?)")
        shutil.rmtree(raw, ignore_errors=True)         # only the plain photos are kept
        prev = dst
        dirs.append(dst)
    cmd = [sys.executable, str(HERE / "eval_beauty.py"), "--passes"] + [str(d) for d in dirs] + \
          ["--out-dir", str(out / "beauty"), "--device", args.device]
    if args.eval:
        cmd += args.eval_args
        sys.exit(subprocess.run(cmd).returncode)
    print("\n[rec] done. Score the passes with:\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))


if __name__ == "__main__":
    main()
