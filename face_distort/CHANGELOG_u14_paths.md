# u14 — recursive-stability data (frontal first)

Goal (Sky t263u–t265u): re-feeding the output at strength 1.0 should keep improving for a few passes,
then barely change (passes 4..10), and come back if it overshoots. It should NOT force every corrected
face to flow 0.

Base: Sky's approved `fdlib/distortions.py` (2026-12-08; eye_vertical p0.35/σ0.08/signed and
forehead_height p0.50/σ0.065/shift kept exactly). DATASET_VERSION = "v8.4m3u14".

## 1. Female two-sided axes (`FEMALE_U14_OVERRIDES`, female branch of `spec_for_gender` only)
* chin_width, chin_length, chin_tip_length, lower_face_scale, nostril_width, nose_tip_width,
  nose_bridge_width, nose_length: `reverse_frac=0.30, reverse_scale=0.7` (30% of active draws go
  the "too small" way at up to 0.7x the ugly-side max). Ugly side p / sigma / tail / max unchanged.
* face_width, cheek_width (bias_pos): narrow_frac 0.12 -> 0.30.
* nostril_width was hard-locked wider-only (UPDATE3_LOCKS + force_ala_widen). It is now
  `lock_exempt` for female, and `force_ala_widen` is turned off for a sample whose nostril_width was
  reversed, so a reversed draw really narrows the alae.
* double_chin, flat_jawline, eye axes, jaw_width: unchanged. No global --reverse-frac.
* DEFAULT_SPEC ("all") and MALE (MALE_SPEC_OVERRIDES / MALE_EXTRA_AXES) unchanged: same spec and
  bit-identical draws/images/flows as before.
* preview_u12.py: `--direction reverse` shows the female nostril narrowing correctly.

## 2. Partial-path samples (opt-in `--path-fracs`, default OFF)
`--path-fracs 0.6,0.3,-0.2` adds, for every distorted variant, kind=`path` pairs:
* input x_t = GT warped by t·d (d = final restoration field of that variant, after realism clip,
  tier scale and Jacobian shrink); target y = GT; saved flow = t·d (same convention:
  y(p) = x_t(p + t·d(p)), landmarks_x = landmarks_y + t·d(landmarks_y)).
* t in (0,1): partly corrected face -> smaller correction near the optimum.
* t < 0: past the GT on the opposite side (e.g. jaw slimmer than GT) -> flow points back to GT.
* A partial whose t·d folds (min Jacobian <= --min-jac) is skipped.
* sample_id `<variant>p<j>` (e.g. `xxx_d03p2`), manifest column `path_frac`, meta `path_frac`,
  `path_parent`. `dataset_stats.json`: n_path, path_by_frac.
* Path samples use their own rng, so distort / identity samples are bit-identical with or without
  --path-fracs (also with --degrade).
* Identity pairs are sized against ALL pairs (distort + path) so they stay ~--id-fraction (5%).
* `--path-prob p` keeps each partial with probability p (size control).
* train/dataset.py needs no change: it loads any kind and its flow_path.
* A negative first value must be written as `--path-fracs=-0.2,0.3` (argparse); `0.6,0.3,-0.2` is fine.

## Cost
With 3 fracs: pairs x~3.7 (K=5: 5 distort + 15 path + ~1 identity per GT), generation time x~1.45,
disk x~3.4 (PNG ~10.8 MB per GT -> ~32 GB for 3000 GT; ~9.6 GB before).

## Tests
`python face_distort\tests\test_u14_paths.py` (new). Old tests updated only where the u14 change or
Sky's 2026-12-08 forehead edit changed an asserted value (test_v8_sampling, test_v84m_male,
test_v84m3_male, test_v84m3b_preview_direction); all pass.
