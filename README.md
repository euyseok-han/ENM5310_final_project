# celeb-warp

**Geometry-only facial beautification learned by reversing synthetic distortions on celebrity portraits.**

`celeb-warp` trains a lightweight U-Net (`FlowUNet`, ~2.0M parameters) to predict a smooth 2D pixel displacement field that restores synthetically distorted celebrity faces back to their original proportions. At inference time, the predicted flow is applied directly to the full-resolution photo via a single spatial remap—strictly preserving original skin texture, lighting, and hair—and supports continuous strength scaling (`--strength s`) as well as recursive passes.

<!-- Optional: copy figs/*.png from the report into assets/ to display figures directly on GitHub -->
<!-- ![Synthetic Distortion Pipeline](assets/fig_method_distortion.png) -->

---

## Core Idea

Paired before/after beautification data does not exist. We invert the supervision direction:

1. **Targets (`y`):** 3,000 female portraits from CelebAMask-HQ (no glasses/hats), aligned with MediaPipe Face Mesh during dataset generation.
2. **Synthetic Inputs (`x`):** Randomized, landmark-anchored local geometric warps across 14 facial axes (eyes, nose/midface, mouth/lips, chin, jaw/cheek/face width, double chin, cheek puff), with **asymmetric reverse distortions** (20–30% at 0.5× scale, 15% jaw/face narrowing) and **5% identity pairs** (`x = y`) so the model learns *when not to edit* already-attractive faces.
3. **Training (`x → y`):** `FlowUNet` (4-level U-Net, 32/64/128/256 channels, GroupNorm, `tanh × 64 px` flow head) is trained with masked L1, VGG16 perceptual, flow L1, total-variation smoothness, and landmark consistency losses. No beauty predictor is ever used in training.
4. **Full-Resolution Inference:** Predicted flow is upsampled and applied once to the original full-resolution image (`--no-refine`, pure geometry warp), requiring no landmarks at test time beyond initial face alignment.

---

## Key Results

### 1. Synthetic Distortion Restoration (`v3` test split, `n = 6,249`, 297 held-out identities, `s = 1.0`)

| Model | Distort ΔPSNR (dB) | Distort EPE (px) | Strong ΔPSNR (dB) | Identity ΔPSNR (dB) | Win Rate (All Tiers) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `u14` (baseline) | +1.68 | 0.774 | +1.17 | −1.88 | 59% |
| `v2` (scratch) | +1.26 | 0.877 | +0.75 | **−0.23** | **74%** |
| `v3` (scratch) | +1.34 | 0.863 | +0.79 | −0.91 | 69% |
| **`ft14` (final)** | **+1.96** | **0.724** | **+1.23** | −2.65 | 59% (77% on distort) |

### 2. Real-Photo Evaluation — Face Research Lab London Set (`n = 49` female neutral-front, `s = 0.9`)

Scored with an independent SCUT-FBP5500 ResNet-18 beauty predictor (1–5 scale, never used in training) and FaceNet (VGGFace2) cosine similarity to pass 0:

| Pass | `ft14` Mean Score | `ft14` Δ vs. Pass 0 | % Improved | FaceNet ID Sim. | `u14` Δ vs. Pass 0 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 (Original) | 3.208 | — | — | 1.000 | — |
| **1** | **3.275** | **+0.067** | **95.9%** | **0.973** | +0.049 |
| **3** | **3.324** | **+0.117** | **98.0%** | **0.917** | +0.100 |
| 5 | 3.345 | +0.137 | 95.9% | 0.884 | +0.133 |

- All passes differ from pass 0 with paired *t*-test and Wilcoxon *p* < 10⁻¹².
- **85% of the 5-pass gain is reached by pass 3**, while FaceNet similarity drops past pass 3—making **passes 1–3 (especially pass 1)** the practical operating range.
- Gains are largest on lower-rated faces (`low10`: +0.100 at pass 1, +0.190 at pass 5; `mid29`: +0.060 → +0.117; `high10`: +0.055 → +0.141).

### 3. Blinded Human Preference Study (`n = 14` respondents, `ft14` vs. Original)

| Condition | Trials | Beautified | Original | Tie | Ex-Tie Preference | Per-Respondent Mean (*p*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pass 1 (30 pairs)** | 420 | 220 (52.4%) | 115 (27.4%) | 85 (20.2%) | **65.7%** | **65.8% ± 15.0%** (`p = 0.0017`, 12/14 > 50%) |
| — `low10` (10 pairs) | 140 | 75 (53.6%) | 29 (20.7%) | 36 (25.7%) | **72.1%** | **73.5% ± 20.4%** (`p = 0.0008`) |
| — `mid` (10 pairs) | 140 | 72 (51.4%) | 44 (31.4%) | 24 (17.1%) | 62.1% | 61.7% ± 21.3% (`p = 0.060`) |
| — `high10` (10 pairs) | 140 | 73 (52.1%) | 42 (30.0%) | 25 (17.9%) | **63.5%** | **63.8% ± 17.8%** (`p = 0.012`) |
| **Pass 3 (8 pairs)** | 112 | 59 (52.7%) | 35 (31.2%) | 18 (16.1%) | **62.8%** | 63.3% ± 29.5% (`p = 0.116`, 2× variance) |

<!-- Optional: display qualitative strips after copying figs/ into assets/ -->
<!-- ![Recursion Strips](assets/fig1_recursion_strips.png) -->
<!-- ![Failure and Trade-off Cases](assets/fig2_failure_cases.png) -->

---

## Repository Structure

```text
face_distort/
├── fdlib/                  # Landmark anchoring, 14-axis distortion specs, alignment, dataset pipeline
├── generate_dataset.py     # Build synthetic (distorted x, GT y, flow) training datasets
├── select_celebahq_subset.py
├── split_manifest.py       # Identity-disjoint train/val/test splits
├── train/
│   ├── models.py           # FlowUNet (~2.0M params) and optional residual refine head
│   ├── losses.py           # Masked L1, VGG16 perceptual, flow L1, TV, landmark consistency
│   ├── warp.py             # Differentiable bilinear grid_sample and full-res remap
│   ├── train.py            # Training & fine-tuning loop (AdamW, AMP, warmup + cosine)
│   ├── infer.py            # Single-pass full-resolution inference (--no-refine, --strength)
│   ├── run_recursive.py    # Multi-pass recursive inference (passes 1..N)
│   ├── eval_testset.py     # Synthetic test evaluation (PSNR, SSIM, EPE, win rate)
│   └── eval_beauty.py      # External SCUT-FBP5500 beauty + FaceNet identity evaluation
├── tests/                  # Unit tests for distortion specs, sampling, and full-res inference
└── requirements.txt
```

---

## Quickstart

### 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r face_distort/requirements.txt
```

Tested on a single NVIDIA RTX 3090 Ti (24 GB VRAM) with PyTorch + CUDA AMP.

### 2. Generate Synthetic Training Data

```bash
python face_distort/generate_dataset.py \
  --input data/celebahq_female_3k \
  --output data/dataset_female_3k_v3 \
  --k 5 --id-fraction 0.05 --size 512 --supersample 2
```

### 3. Train / Fine-Tune `FlowUNet`

```bash
# Train from scratch on v3
python -m face_distort.train.train \
  --data data/dataset_female_3k_v3 \
  --out runs/flow_female_v3 \
  --model flow --lr 2e-4 --epochs 20

# Fine-tune u14 on v3 (final model: ft14)
python -m face_distort.train.train \
  --data data/dataset_female_3k_v3 \
  --out runs/flow_female_v3_ft14 \
  --init runs/flow_female_front_u14/best.pt \
  --model flow --lr 5e-5 --epochs 4
```

### 4. Inference

```bash
# Single-pass pure geometric warp (recommended: strength 0.9)
python -m face_distort.train.infer \
  --ckpt runs/flow_female_v3_ft14/best.pt \
  --input path/to/photos \
  --out-dir infer_out \
  --strength 0.9 --no-refine

# Multi-pass recursive inference (passes 1..5) + automatic beauty & identity evaluation
python -m face_distort.train.run_recursive \
  --ckpt runs/flow_female_v3_ft14/best.pt \
  --input path/to/photos \
  --out-dir recursive_out \
  --passes 5 --strength 0.9 --eval --eval-args --identity
```

### 5. Evaluation

```bash
# Synthetic test set metrics (PSNR, SSIM, EPE, win rate)
python -m face_distort.train.eval_testset \
  --ckpt runs/flow_female_v3_ft14/best.pt \
  --data data/dataset_female_3k_v3

# Independent SCUT-FBP5500 attractiveness + FaceNet identity similarity
python -m face_distort.train.eval_beauty \
  --infer-dir infer_out \
  --input path/to/photos \
  --out-dir beauty_eval_out \
  --identity
```

---

## Limitations & Scope

- **Female-only & training prior bias:** Only the female model is evaluated here; CelebAMask-HQ under-represents East/Southeast Asian faces and higher-BMI/overweight faces, so edits on those groups are weaker or conservative.
- **Over-recursion trade-off:** Beyond pass 3, jawline narrowing and eye enlargement can accumulate and drift identity (mean FaceNet similarity drops from `0.973` at pass 1 to `0.884` at pass 5).
- **Pose:** Designed for frontal and moderate-yaw portraits; full profile views are out of scope.
- **Research prototype:** Intended for academic study of geometry-only facial warping, not commercial deployment.
