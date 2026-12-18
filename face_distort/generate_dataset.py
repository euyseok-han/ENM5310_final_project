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
from fdlib.attributes import find_attr_file, gender_of, load_attr_file, lookup
from fdlib.landmarks import GROUPS, ensure_model
from fdlib.split import assign_splits

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ["sample_id", "gt_id", "identity_id", "kind", "k", "x_path", "y_path", "meta_path",
          "flow_path", "active", "severity", "split", "gender", "severity_tier", "tier_scale", "yaw_deg",
          # width / asymmetry QA columns (every sampled value is also in meta/<sample_id>.json)
          "dataset_version", "face_width", "width_asym_tier", "width_asym_weak_mul", "width_asym_side",
          "realized_width_right", "realized_width_left", "inverse_residual_px", "jacobian_min_face",
          "field_scale", "jac_scale",
          # partial-path samples (kind=path); empty for distort / identity rows
          "path_frac"]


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
    with open(path, encoding="utf-8") as f:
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
    ap.add_argument("--id-fraction", type=float, default=0.05,
                    help="fraction of ALL pairs that are identity pairs (x=y, no geometric change)")
    ap.add_argument("--path-fracs", default=None,
                    help="opt-in (default off): comma list of fractions t, e.g. 0.6,0.3,-0.2. For EVERY "
                         "distorted variant also write kind=path pairs whose input is the same final field "
                         "scaled by t (x_t = GT warped by t*d; t<0 = past the GT on the opposite side), "
                         "target y = GT, saved flow = t*d. Teaches 'smaller correction near the optimum' "
                         "and 'overshoot -> come back'. Adds len(fracs) pairs per variant. Identity pairs "
                         "are then sized against ALL pairs so they stay ~--id-fraction. A partial whose "
                         "t*d folds (Jacobian <= --min-jac) is skipped.")
    ap.add_argument("--path-prob", type=float, default=1.0,
                    help="keep each partial with this probability (own rng; 1.0 = all)")
    ap.add_argument("--size", type=int, default=512, help="output crop size (square)")
    ap.add_argument("--supersample", type=int, default=2,
                    help="warp at size*N then INTER_AREA downscale (reduces resampling softness)")
    ap.add_argument("--eye-dist", type=float, default=0.25, help="inter-iris distance / crop size after alignment")
    ap.add_argument("--eye-y", type=float, default=0.40, help="eye-midpoint height / crop size")
    ap.add_argument("--max-yaw", type=float, default=0.30, help="skip if |yaw ratio| above (0 = frontal)")
    ap.add_argument("--pose3d", action="store_true",
                    help="3D-aware distortion for turned heads (undo yaw -> distort -> re-rotate, "
                         "far-side damping). Uses --min/--max-yaw-deg instead of --max-yaw.")
    ap.add_argument("--min-yaw-deg", type=float, default=0.0, help="with --pose3d: skip faces with |yaw| below")
    ap.add_argument("--max-yaw-deg", type=float, default=45.0, help="with --pose3d: skip faces with |yaw| above")
    ap.add_argument("--no-far-damp", action="store_true", help="with --pose3d: disable far-side damping (ablation)")
    ap.add_argument("--far-side-mode", choices=["uniform", "foreshorten"], default="foreshorten",
                    help="with --pose3d: how the FAR (receding) half of a turned face is warped. "
                         "foreshorten (default): its horizontal displacement is scaled by the far/near half-width "
                         "ratio (perspective foreshortening), so its relative change is <= the near half's. "
                         "uniform: same pixel push on both halves. Identical at yaw 0.")
    ap.add_argument("--max-pad", type=float, default=0.15, help="skip if crop leaves the image by more than this fraction")
    ap.add_argument("--severity", default="natural",
                    help="natural|mixed|dramatic|ugly|low|mild|medium|high|<float>. "
                         "natural (권장): 각 유형이 자기 확률 p로 독립적으로 켜지고(Bernoulli), 켜진 유형의 세기는 대부분 작고, "
                         "합쳐도 실제 사람처럼 보이게 2.75σ로 자릅니다. "
                         "natural은 샘플마다 전체 세기 배율을 연속으로 고르고(STRENGTH_RANGE), 일부 샘플은 축 1~3개만 켭니다(SPARSE_FRAC). "
                         "목표는 많이 왜곡하는 게 아니라 덜 매력적이면서 있을 법한 얼굴입니다. "
                         "축별 방향과 값은 fdlib/distortions.py의 DEFAULT_SPEC (남자: MALE_SPEC_OVERRIDES).")
    ap.add_argument("--p-scale", type=float, default=1.0, help="multiplier for all distortion probabilities")
    ap.add_argument("--morph-scale", type=float, default=1.0,
                    help="user multiplier on the generic Western-population proportion/angle layer. "
                         "Effective scale is DEFAULT_MORPH_SCALE (0.24) times this value, so "
                         "default 1.0 = the designed 0.24 of one pop SD per trait; 0 disables it.")
    ap.add_argument("--width-asym-prob", type=float, default=0.18,
                    help="fraction of samples with left/right unbalanced face width (0 disables). "
                         "Tiered, see --width-asym-tier-probs. Applied in the frontalized frame.")
    ap.add_argument("--width-asym-tier-probs", nargs=3, type=float, default=None,
                    metavar=("MILD", "STRONG", "EXTREME"),
                    help="split of the asym samples (default 0.50 0.43 0.07). mild: weak side moves "
                         "30-60%% of the dominant side; strong: weak side does not move (0%%); "
                         "extreme: weak side moves the OPPOSITE way (-30..-70%%), keep it rare.")

    ap.add_argument("--min-active", type=int, default=None,
                    help="subset 방식일 때만 사용 (natural/ugly는 기본으로 전부 적용하므로 무시)")
    ap.add_argument("--max-active", type=int, default=None,
                    help="subset 방식일 때만 사용 (natural/ugly는 기본으로 전부 적용하므로 무시)")
    ap.add_argument("--no-sample-all", action="store_true",
                    help="natural/ugly에서도 n개만 고르게 함 (subset 방식)")
    ap.add_argument("--sigma-scale", type=float, default=None,
                    help="전체 왜곡 세기 배율 (기본: natural 0.30, ugly 1.10, 그 외 1.0). "
                         "합친 결과가 과하면 realism-clip이 더 줄입니다.")
    ap.add_argument("--no-tiers", action="store_true",
                    help="natural의 샘플 전체 세기 배율(연속 또는 티어)을 끄고 전부 전체 세기로 둠")
    ap.add_argument("--tier-probs", nargs=3, type=float, default=None,
                    metavar=("ALMOST", "SLIGHT", "STRONG"),
                    help="STRENGTH_MODE='tiers' 일 때만: almost/slight/strong 비율 (기본 1/3 1/3 1/3). 합이 1이 아니면 정규화")
    ap.add_argument("--tier-scales", nargs=3, default=None,
                    metavar=("ALMOST", "SLIGHT", "STRONG"),
                    help="STRENGTH_MODE='tiers' 일 때만: 각 티어 배율 범위 lo,hi (기본 0.12,0.28 0.45,0.70 0.97,1.03). "
                         "strong≈1.0이 전체 세기")
    ap.add_argument("--gender", choices=["male", "female", "all"], default="all",
                    help="CelebA Male 속성으로 필터하고, 성별별 왜곡 방향을 씁니다. "
                         "attr 파일이 없어도 폴더가 이미 나뉘어 있으면 이 값으로 태그만 붙입니다.")
    ap.add_argument("--attr-file", default=None,
                    help="CelebAMask-HQ\\CelebAMask-HQ-attribute-anno.txt 또는 list_attr_celeba.txt. "
                         "파일은 CelebAMask-HQ 폴더 안에 있습니다. 생략하면 input/상위 폴더에서 자동 탐색합니다.")
    ap.add_argument("--fh-factor", type=float, default=0.5, help="hairline extrapolation (x glabella->oval-top)")
    ap.add_argument("--min-jac", type=float, default=0.5, help="min Jacobian determinant; field is shrunk if violated")
    ap.add_argument("--realism-clip", type=float, default=None,
                    help="왜곡된 얼굴형이 실제 얼굴 분포 nσ 안에 있도록 필드를 줄임 "
                         "(기본: natural/ugly 2.75σ of CelebA ordinary (or bundled prior), 그 외 2.5; 0=끄기). "
                         "direction_prior_{gender}.json이 있으면 그 ordinary 표준편차를 씁니다.")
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


def resolve_active_counts(a):
    lo, hi, peak = D.default_active_range(a.severity)
    if a.min_active is None:
        a.min_active = lo
    if a.max_active is None:
        a.max_active = hi
    if a.max_active < a.min_active:
        sys.exit("--max-active must be >= --min-active")
    return peak


def resolve_natural_defaults(a):
    """Fill sample_all, sigma_scale, realism_clip from the severity preset.

    natural applies every axis with mostly-moderate strengths. The field is
    then clipped only if the warped face exceeds `--realism-clip` σ of the
    CelebA ordinary feature stats (direction_prior_{gender}.json). The clip
    is a cap, not the main gain control: raising --sigma-scale is visible
    until that cap is hit.
    """
    sample_all = D.uses_sample_all(a.severity) and not getattr(a, "no_sample_all", False)
    a.sample_all = bool(sample_all)
    if getattr(a, "sigma_scale", None) is None:
        a.sigma_scale = 0.30 if a.severity == "natural" else (1.10 if a.severity == "ugly" else 1.0)
    if a.realism_clip is None:
        a.realism_clip = 2.75 if sample_all else 2.5
    # severity tiers: default on for natural only (strong tier ×≈1).
    no_tiers = bool(getattr(a, "no_tiers", False))
    a.use_tiers = bool(a.severity == "natural" and sample_all and not no_tiers)
    # sparse samples (SPARSE_FRAC in fdlib/distortions.py): natural only
    a.use_sparse = bool(a.severity == "natural" and sample_all)
    try:
        a.width_asym_tier_probs = D.parse_width_asym_tier_probs(getattr(a, "width_asym_tier_probs", None))
        a.tier_probs = D.parse_tier_probs(getattr(a, "tier_probs", None))
        a.tier_scales = D.parse_tier_scales(getattr(a, "tier_scales", None))
    except ValueError as e:
        raise SystemExit(str(e))
    return a


def filter_by_gender(imgs, gender, attr_path, input_dir):
    """Return (kept_paths, genders_by_path, attr_path_used)."""
    gender = (gender or "all").lower()
    found = find_attr_file(attr_path, input_dir)
    if not found:
        if gender in ("male", "female"):
            print(f"warning: no attribute file found; tagging all {len(imgs)} images as {gender} "
                  f"(pass --attr-file to actually filter)")
            return imgs, {p: gender for p in imgs}, None
        return imgs, {p: "" for p in imgs}, None
    print(f"attr file: {found}")
    _, table = load_attr_file(found)
    kept, genders, missing = [], {}, 0
    for p in imgs:
        rec = lookup(table, p)
        g = gender_of(rec) if rec else None
        if rec is None:
            missing += 1
            if gender in ("male", "female"):
                continue
            genders[p] = ""
            kept.append(p)
            continue
        if gender in ("male", "female") and g != gender:
            continue
        genders[p] = g or ""
        kept.append(p)
    if missing:
        skipped = f", {missing} with no attr entry were skipped" if gender in ("male", "female") else f", {missing} had no attr entry (gender left blank)"
        print(f"gender={gender}: {len(kept)}/{len(imgs)} images kept{skipped}")
    else:
        print(f"gender={gender}: {len(kept)}/{len(imgs)} images kept")
    return kept, genders, found



def merge_partial_into_manifest(out_dir):
    """Promote / merge manifest_partial.csv into manifest.csv.

    --resume rewrites manifest_partial from scratch, so any unfinished batch
    must be folded into manifest.csv first. Safe to call even if one file is
    missing. Returns the number of rows in manifest.csv afterwards.
    """
    man = os.path.join(out_dir, "manifest.csv")
    part = os.path.join(out_dir, "manifest_partial.csv")
    rows, fields = [], list(FIELDS)
    if os.path.exists(man):
        with open(man, encoding="utf-8") as f:
            r = csv.DictReader(f)
            rows = list(r)
            if r.fieldnames:
                fields = list(dict.fromkeys(list(r.fieldnames) + list(FIELDS)))
    n0 = len(rows)
    if os.path.exists(part):
        with open(part, encoding="utf-8") as f:
            extra = list(csv.DictReader(f))
        seen = {r.get("sample_id") for r in rows}
        add = [r for r in extra if r.get("sample_id") not in seen]
        rows.extend(add)
        if extra and extra[0]:
            fields = list(dict.fromkeys(fields + list(extra[0].keys())))
        print(f"merged manifest_partial: {n0} + {len(add)} = {len(rows)} rows")
    elif not rows:
        return 0
    # keep only known columns plus any extras already present
    if not rows:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def code_fingerprint():
    """sha256 over the generator sources actually used for this run (recorded in config.json)."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    h, files = hashlib.sha256(), []
    for root, _, fns in os.walk(here):
        for fn in sorted(fns):
            if fn.endswith(".py") and "__pycache__" not in root:
                p = os.path.join(root, fn)
                files.append(os.path.relpath(p, here))
                with open(p, "rb") as f:
                    h.update(fn.encode() + f.read())
    return h.hexdigest(), sorted(files)


def write_config(a, cfg, jobs):
    """Full, versioned record of how this dataset was made (args + spec + constants + env)."""
    import platform
    import cv2
    import numpy as np
    sha, files = code_fingerprint()
    consts = {k: getattr(D, k) for k in (
        "DATASET_VERSION", "WIDTH_MAX_BOOST", "WIDTH_AMT_MAX", "PREVIEW_19_AMT",
        "WIDTH_ASYM_AMT_MAX", "PREVIEW_19_ASYM_AMT", "WIDTH_ASYM_TIERS",
        "DEFAULT_WIDTH_ASYM_TIER_PROBS", "WIDTH_ASYM_WEAK_MUL", "WIDTH_ASYM_MIN_AMT",
        "FLAT_JAW_AMT_MAX")}
    rec = dict(dataset_version=D.DATASET_VERSION, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               code_sha256=sha, code_files=files,
               env=dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__),
               n_input_images=len(jobs),
               seeding="per-GT rng = default_rng([seed, sha256(gt_id)[:8]]) -> independent of file order/--limit/--resume",
               width_and_asym_constants=consts,
               landmark_groups=GROUPS, args={k: v for k, v in vars(a).items()}, spec=cfg["spec"])
    with open(os.path.join(a.output, "config.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def write_stats(out_dir, rows):
    """Distribution summary so severity/asym/width coverage can be checked before training."""
    import numpy as np
    from collections import Counter
    dist = [r for r in rows if r.get("kind") == "distort"]
    paths = [r for r in rows if r.get("kind") == "path"]
    st = dict(dataset_version=D.DATASET_VERSION, n_pairs=len(rows), n_distort=len(dist),
              n_identity=sum(r.get("kind") == "identity" for r in rows),
              n_path=len(paths),
              path_by_frac=dict(Counter(str(r.get("path_frac", "")) for r in paths)),
              by_split=dict(Counter(r.get("split", "") for r in rows)),
              by_severity_tier=dict(Counter(r.get("severity_tier", "") for r in rows)),
              by_width_asym_tier=dict(Counter(r.get("width_asym_tier", "") for r in dist)))
    fwv = np.array([v for v in (_f(r.get("face_width")) for r in dist) if v is not None])
    if fwv.size:
        a = np.abs(fwv)
        st["face_width_abs_percentiles"] = {p: round(float(np.percentile(a, p)), 4) for p in (50, 75, 90, 95, 99, 99.9, 100)}
        st["face_width_widen_fraction"] = round(float((fwv > 0).mean()), 3)
    rw = np.array([max(v for v in (_f(r.get("realized_width_right")), _f(r.get("realized_width_left"))) if v is not None)
                   for r in dist if _f(r.get("realized_width_right")) is not None])
    if rw.size:
        st["realized_width_max_side_percentiles"] = {p: round(float(np.percentile(rw, p)), 4) for p in (50, 90, 99, 100)}
    sc = np.array([v for v in (_f(r.get("jac_scale")) for r in dist) if v is not None])
    if sc.size:   # share of samples whose whole field was shrunk by the smoothness (Jacobian) limit
        st["jacobian_shrunk_fraction(jac_scale<0.95)"] = round(float((sc < 0.95).mean()), 3)
    res = np.array([v for v in (_f(r.get("inverse_residual_px")) for r in dist) if v is not None])
    if res.size:
        st["inverse_residual_px"] = dict(p50=round(float(np.percentile(res, 50)), 4),
                                         p99=round(float(np.percentile(res, 99)), 4), max=round(float(res.max()), 4))
    ids_by_split = {}
    for r in rows:
        ids_by_split.setdefault(r.get("split", ""), set()).add(r["identity_id"])
    sp = [k for k in ids_by_split if k]
    st["identity_leak_between_splits"] = sorted(
        {i for a_ in sp for b_ in sp if a_ < b_ for i in ids_by_split[a_] & ids_by_split[b_]})[:20]
    st["n_identities"] = len({r["identity_id"] for r in rows})
    with open(os.path.join(out_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    return st


def main():
    a = build_parser().parse_args()
    peak = resolve_active_counts(a)
    a = resolve_natural_defaults(a)
    try:
        a.path_fracs = list(PL.parse_path_fracs(a.path_fracs)) or None
    except ValueError as e:
        sys.exit(str(e))
    if not (0.0 < float(a.path_prob) <= 1.0):
        sys.exit("--path-prob must be in (0, 1]")
    imgs = list_images(a.input)
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        sys.exit("no images found")
    imgs, gender_of_path, attr_used = filter_by_gender(imgs, a.gender, a.attr_file, a.input)
    if not imgs:
        sys.exit(f"no images left after --gender {a.gender} filter (check --attr-file)")
    for sub in ["gt", "x", "meta"] + (["flow"] if a.save_flow else []):
        os.makedirs(os.path.join(a.output, sub), exist_ok=True)

    # Distortion spec: DEFAULT_SPEC (female / shared) or the male model (spec_for_gender).
    # With --gender all, pipeline.py still uses the male / female spec for tagged images.
    stamped = {g for g in gender_of_path.values() if g in ("male", "female")}
    if a.gender in ("male", "female"):
        spec = D.spec_for_gender(a.gender)
    elif len(stamped) == 1:
        only = next(iter(stamped))
        spec = D.spec_for_gender(only)
        print(f"using {only} distortion directions (all tagged images are {only})")
    else:
        spec = D.spec_for_gender("all")
    gender_for_prior = a.gender if a.gender in ("male", "female") else (
        next(iter(stamped)) if len(stamped) == 1 else "all")
    fj = spec.get("flat_jawline") or {}
    print(f"flat_jawline: p={fj.get('p')} sigma={fj.get('sigma')} "
          f"cap={D.FLAT_JAW_AMT_MAX} (Bernoulli even under natural)")
    fh, fw = spec.get("forehead_height") or {}, spec.get("forehead_width") or {}
    print(f"forehead: height p={fh.get('p')} sigma={fh.get('sigma')}  "
          f"width p={fw.get('p')} sigma={fw.get('sigma')}")
    print(f"region_morph: morph_scale={a.morph_scale} "
          f"effective={D.effective_morph_scale(a.morph_scale):.4f} "
          f"(DEFAULT_MORPH_SCALE * morph_scale; 0 disables)")
    rev = [k for k, v in spec.items() if v.get("reverse_frac")]
    if rev:
        print("reverse side (frac x scale): " + ", ".join(
            f"{k} {spec[k]['reverse_frac']}x{spec[k].get('reverse_scale', 1.0)}" for k in rev))
    if a.path_fracs:
        n_p = len(a.path_fracs) * float(a.path_prob)
        print(f"path samples: fracs={a.path_fracs} prob={a.path_prob} -> ~{n_p:.2f} extra pairs per "
              f"distorted variant (~x{1 + n_p:.2f} dataset); identity pairs sized to "
              f"{a.id_fraction:.0%} of all pairs")
    else:
        print("path samples: off (--path-fracs not set)")
    extra = [k for k in D.MALE_EXTRA_AXES if k in spec]
    if extra:
        print("male-only axes: " + ", ".join(
            f"{k} p={spec[k].get('p')} sigma={spec[k].get('sigma')}" for k in extra)
            + f"; forehead_height profile={(spec.get('forehead_height') or {}).get('profile', 'band')}")
    if a.sample_all:
        print(f"preset={a.severity}: each type on with its own p (Bernoulli), mostly-small strengths, "
              f"sigma_scale={a.sigma_scale}, realism-clip={a.realism_clip}σ "
              f"(goal: less attractive but still a real-looking face)")
        if getattr(a, "use_tiers", False) and D.STRENGTH_MODE == "continuous":
            print(f"strength: continuous scale U[{D.STRENGTH_RANGE[0]:.2f},{D.STRENGTH_RANGE[1]:.2f}]"
                  f"^{D.STRENGTH_POWER:g} (STRENGTH_MODE in fdlib/distortions.py; "
                  f"identity pairs stay --id-fraction={getattr(a, 'id_fraction', 0.05)})")
            if getattr(a, "tier_probs", None) is not None and (a.tier_probs != D.parse_tier_probs(None)
                                                                  or a.tier_scales != D.parse_tier_scales(None)):
                print("  note: --tier-probs/--tier-scales apply only with STRENGTH_MODE='tiers'")
        elif getattr(a, "use_tiers", False):
            print("severity tiers:", D.format_tier_settings(a.tier_probs, a.tier_scales),
                  f"  (strong ≈ full field; identity pairs stay --id-fraction={getattr(a, 'id_fraction', 0.05)})")
        else:
            print("severity tiers: off (every distort sample uses the full field)")
        if getattr(a, "use_sparse", False) and D.SPARSE_FRAC > 0:
            print(f"sparse samples: {D.SPARSE_FRAC:.0%} of distort samples turn on only "
                  f"{D.SPARSE_N[0]}-{D.SPARSE_N[1]} axes (SPARSE_FRAC / SPARSE_N in fdlib/distortions.py)")
    clip_prior = D.load_real_prior(gender=gender_for_prior)
    if clip_prior and clip_prior.get("_path"):
        print(f"realism-clip stats: {clip_prior['_path']} (ordinary stds; signs not applied)")
    elif clip_prior:
        print("realism-clip stats: bundled portrait prior (raw stds, no inflate)")
    cfg = dict(vars(a), out=a.output, spec=spec, grid=a.size // 2, peak_active=peak,
               attr_file=attr_used, clip_prior=clip_prior,
               sample_all=bool(a.sample_all), sigma_scale=float(a.sigma_scale),
               use_tiers=bool(getattr(a, "use_tiers", False)),
               use_sparse=bool(getattr(a, "use_sparse", False)),
               tier_probs=getattr(a, "tier_probs", None),
               tier_scales=getattr(a, "tier_scales", None))
    cfg["spec"] = spec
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
        jobs.append((gi, p, gt_id, str(ident), gender_of_path.get(p, "")))

    n_ident, n_gt = len({j[3] for j in jobs}), len(jobs)
    if sum(a.split) > 0 and n_gt > 1 and n_ident == n_gt:
        print(f"WARNING: {n_ident} identities for {n_gt} images -> every image is its own identity, so the "
              f"train/val/test split is by IMAGE, not by person. If one celebrity has several photos they "
              f"can leak across splits. Pass --identity-map (e.g. identity_CelebA.txt) or put each "
              f"person in her own sub-folder (--identity-from parent).")
    n_unk = sum(str(j[3]).startswith("unk_") for j in jobs)
    if n_unk:
        print(f"WARNING: {n_unk} images missing from --identity-map were given unique 'unk_*' identities.")

    mpath = os.path.join(a.output, "manifest.csv")
    done_gt, rows = set(), []
    if a.resume:
        # Fold any leftover partial into manifest.csv first; otherwise a new
        # resume run would overwrite manifest_partial and drop those rows.
        merge_partial_into_manifest(a.output)
        if os.path.exists(mpath):
            rows = list(csv.DictReader(open(mpath, encoding="utf-8")))
            for r in rows:
                r.setdefault("gender", "")
                r.setdefault("severity_tier", "")
                r.setdefault("tier_scale", "")
                for _k in FIELDS:
                    r.setdefault(_k, "")
            done_gt = {r["gt_id"] for r in rows}
            jobs = [j for j in jobs if j[2] not in done_gt]
            print(f"resume: {len(done_gt)} GT already done, {len(jobs)} remaining")
        else:
            print("resume: no manifest.csv yet, starting from scratch")
    write_config(a, cfg, jobs)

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
    with open(os.path.join(a.output, "manifest_partial.csv"), "w", newline="", encoding="utf-8") as pf:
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
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.remove(os.path.join(a.output, "manifest_partial.csv"))
    st = write_stats(a.output, rows)
    print("width asym tiers:", st["by_width_asym_tier"], " severity tiers:", st["by_severity_tier"])
    if st["identity_leak_between_splits"]:
        print("ERROR: identities present in more than one split:", st["identity_leak_between_splits"])
    sk_path = os.path.join(a.output, "skipped.csv")
    new_file = not (a.resume and os.path.exists(sk_path))
    with open(sk_path, "w" if new_file else "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["path", "reason"])
        w.writerows(skipped)
    from collections import Counter
    n_gt = len({r["gt_id"] for r in rows})
    print(f"\ndone in {time.time()-t0:.1f}s: {len(rows)} pairs from {n_gt} GT images "
          f"({sum(r['kind']=='identity' for r in rows)} identity, "
          f"{sum(r['kind']=='path' for r in rows)} path pairs); skipped {len(skipped)}: "
          f"{dict(Counter(s[1] for s in skipped))}")
    print(f"manifest: {mpath}   skip log: {os.path.join(a.output, 'skipped.csv')}")


if __name__ == "__main__":
    main()
