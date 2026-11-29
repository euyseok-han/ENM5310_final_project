# face_distort — 셀럽 GT → 현실적인 미세 왜곡 x 데이터셋 생성기

목표: 셀럽 사진 `y`(정답)에서 "있을 법한" 미세 왜곡 `x = D(y; d)`를 만들어 `(x, y)` 쌍을 자동 생성.
U-Net `G(x) ≈ y` 학습용. 왜곡은 실제 사람 얼굴로 보일 정도의 강도이되, 매력도가 분명하게 떨어지도록 설계했습니다.

## 설치 / 실행
```bash
pip install -r requirements.txt          # face_landmarker.task 모델은 없으면 자동 다운로드 (models/ 에 동봉)
python generate_dataset.py --input celeb_images/ --output dataset/ -k 5 --size 512 --save-flow
python make_preview.py --dataset dataset/ --out-dir . --landmarks-from celeb_images/   # preview.png, landmarks.png
python demo_individual.py some_face.jpg      # 왜곡 종류별 단독 적용(+2σ) 확인용
python sanity_check.py dataset/              # 자동 점검 (Jacobian, flow 일치, 랜드마크, 선명도)
python split_manifest.py dataset/manifest.csv --ratios 0.8 0.1 0.1   # identity 기준 split 재계산
```
주요 옵션: `-k`(GT당 왜곡 변형 수, 기본 5) `--id-fraction`(전체 쌍 중 x≈y identity 쌍 비율, 기본 0.10)
`--severity low|mild|medium|high|mixed|숫자`(기본 mixed = 샘플마다 ×U[0.65,1.40]; **low/mild ≈ 이전 기본 강도**)
`--p-scale` `--min-active`(기본 2) `--max-active`(기본 6) `--spec spec.json|mild`(mild는 예전 11종·약한 σ 프리셋)
`--size`(기본 512) `--supersample`(기본 2) `--seed` `--workers` `--save-flow` `--identity-map` `--resume` `--limit`.
1000장 × (5 변형 + ~0.5 identity) ≈ 5,500쌍: 8코어에서 약 3~4분(테스트: 29장/158쌍 5.8초), PNG 기준 약 2.5GB.

## 출력 구조
```
dataset/gt/<gt_id>.png                 정답 y (정렬·크롭, GT당 1장 — 변형들이 공유)
dataset/x/<gt_id>_d00..dK-1.png        왜곡 입력 x   /   <gt_id>_i00.png : identity 쌍 입력
dataset/meta/<sample_id>.json          샘플링된 d, severity, 열화 파라미터, landmarks_y / landmarks_x (478×2 px), 정렬행렬, Jacobian 등
dataset/flow/<sample_id>.npy           (--save-flow) 복원 flow d, float16 (R,R,2), 단위=출력 픽셀, y(p)=x(p+d(p))
dataset/manifest.csv                   sample_id, gt_id, identity_id, kind(distort|identity), x/y/meta/flow 경로, active, severity, split
dataset/skipped.csv                    얼굴 없음/여러 명/옆얼굴/패딩과다/읽기오류 로그
dataset/config.json                    사용한 인자 + 랜드마크 그룹 인덱스
```
- **identity_id**: `--identity-map`(CelebA `identity_CelebA.txt` 형식 `파일명 id`) → 없으면 하위 폴더명 → 없으면 파일명(=각자 1 identity).
  split은 identity 기준(같은 사람의 모든 이미지/변형이 한 split에만 들어감, 누수 0 확인함).
- 랜덤은 `np.random.default_rng([seed, 이미지 인덱스])` → worker 수와 무관하게 비트 단위로 재현됨(1 vs 4 worker 파일 md5 일치 확인).

## 얼굴 구조 인식 (눈이 눈인지, 턱이 턱인지)
MediaPipe **FaceLandmarker**(Face Mesh, 468 + iris 10 = 478점)가 각 점에 고정된 의미(인덱스)를 줍니다. 별도 학습 없이
"인덱스 33,133,… = 오른쪽 눈 윤곽" 식으로 부위를 안다. 정의: `fdlib/landmarks.py::GROUPS` (MediaPipe 관례: right/left = 피사체 기준).
| 그룹 | 용도 |
|---|---|
| right/left_eye(16점), iris(5점) | 눈 크기/비대칭/미간 + 얼굴 정렬(홍채 중심) |
| right/left_brow(10점) | 눈썹–눈 거리, 눈 기울기 때 눈썹 꼬리, 이마 변형 때 고정 anchor |
| nose_bridge, nose_base, nose_tip, right/left_ala | 콧볼·콧구멍, 코 길이, 코끝 너비, 콧대 휨 |
| lips_outer/inner, upper/lower_lip, 입꼬리 61·291, philtrum(2↔0) | 입 너비, 입술 두께, 인중 길이 |
| right/left_cheek | 광대 너비, 좌우 비대칭 |
| jawline(234→152→454, 21점), chin | 턱 너비/턱 길이, 한쪽 턱선 |
| face_oval(36점), forehead_oval(상단 11점) | 이마. **메쉬는 헤어라인까지 안 올라가므로** 이마 상단점을 glabella→oval-top 거리의 0.5배 위로 외삽(`forehead_points`, landmarks.png의 노란 +/o) |
- 정렬: 두 홍채 중심으로 roll 보정 + 스케일(눈 간격 = 크기×0.25, 눈 높이 0.40) → 모든 쌍이 같은 구도. 정렬된 이미지에서 랜드마크를 **다시 검출**해 사용.
- 필터: 얼굴 0개/2개 이상 skip, `|yaw ratio| > --max-yaw`(기본 0.30, 정면 0)면 skip, 크롭이 원본 밖으로 15% 넘게 벗어나면 skip.

## 왜곡 종류와 기본 범위
σ는 severity 1.0 기준, ±2σ로 clip. fw = 얼굴 너비(양쪽 귀 랜드마크 거리). 스케일 값은 상대 변화(0.10 = 10%).

**방향**은 매력도가 떨어지는 쪽으로 고정했습니다. ±를 남긴 것은 양쪽 모두 분명한 매력 감소(눈 비대칭, 짧은/긴 턱, 눈썹–눈 간격이 너무 좁거나 넓음)인 경우뿐입니다.

**샘플링:** 먼저 개수 n을 3–5 부근에서 뽑고(최소 2, 최대 6, 평균 ≈ 4.0, 약 82%가 3–5개), 아래 가중치 p에 비례해 n개를 뽑습니다. **인중·코 길이·콧볼·눈 tilt·턱**은 가중치를 높여 각 약 40%의 샘플에 들어갑니다(샘플당 중요 왜곡 평균 ≈ 2개). 나머지 유형은 각 약 10–15%.

| 이름 | 가중치 p (포함률) | σ | 방향 | 설명 |
|---|---|---|---|---|
| **eye_tilt** | 0.75 (~39%) | 0.028 fw | 처지는 쪽만 | 눈꼬리(outer canthus)가 처짐. 중요 |
| eye_tilt_asym | 0.18 (~13%) | 0.018 fw | 처지는 쪽만 | 한쪽 눈만 추가로 더 처짐 |
| eye_asym_shift | 0.18 (~11%) | 0.018 fw | ± | 한쪽 눈만 위/아래 이동 |
| eye_asym_scale | 0.15 (~10%) | 0.075 | ± | 한쪽 눈만 크기 변화 |
| eye_distance | 0.22 (~15%) | 0.032 fw | 넓히는 쪽만 | 미간(눈 사이 거리) 넓힘 |
| eye_size | 0.20 (~13%) | 0.090 | 작아지는 쪽만 | 두 눈 축소 (세로 변화가 가로의 1/0.6배) |
| brow_eye_gap | 0.18 (~11%) | 0.020 fw | ± | 눈썹–눈 거리. +는 눈썹이 올라가 간격이 커짐 |
| **nostril_width** | 0.75 (~40%) | 0.130 | 커지는 쪽만 | 콧볼/콧구멍 가로 확대 (세로 0.3배). 중요 |
| **nose_length** | 0.72 (~41%) | 0.030 fw | 길어지는 쪽만 | 코끝·콧날개가 아래로 — 코 길어짐. 중요 |
| nose_tip_width | 0.18 (~11%) | 0.160 | 커지는 쪽만 | 코끝 넓어짐 |
| nose_deviate | 0.18 (~11%) | 0.026 fw | 좌/우 랜덤 | 콧대가 한쪽으로 휨 (뿌리보다 끝이 더 많이) |
| midface_length | 0.22 (~14%) | 0.028 fw | 길어지는 쪽만 | 눈–입 중안부가 길어짐 (입은 내려가고 눈은 고정) |
| **philtrum_length** | 0.75 (~41%) | 0.022 fw | 길어지는 쪽만 | 인중 길어짐 (코는 고정, 윗입술·입이 아래로). 중요 |
| mouth_width | 0.20 (~13%) | 0.110 | 좁아지는 쪽만 | 입 너비 축소 |
| lips_thin | 0.18 (~13%) | 0.180 | 얇아지는 쪽만 | 입술을 세로로 축소 |
| **jaw_width** | 0.75 (~41%) | 0.045 fw | 커지는 쪽만 | 턱선(턱 각) 바깥으로 — 턱 키우기. 중요 |
| chin_length | 0.18 (~11%) | 0.032 fw | ± | 긴 턱(+) / 짧은·무턱(−). 양쪽 모두 매력 감소 |
| cheek_width | 0.20 (~13%) | 0.028 fw | 커지는 쪽만 | 광대가 바깥으로 넓어짐 |
| face_asymmetry | 0.22 (~14%) | 0.028 fw | 한쪽만 | 한쪽 광대·턱선이 넓어지고, 같은 쪽 입꼬리가 처짐 |
| forehead_height | 0.18 (~11%) | 0.052 fw | 커지는 쪽만 | 헤어라인 위로 — 이마 높아짐 |
| forehead_width | 0.15 (~10%) | 0.032 fw | 커지는 쪽만 | 관자놀이 바깥으로 |

강도(severity) 배율을 곱한 뒤 가우시안으로 샘플링합니다. 기본 mixed는 ×U[0.65, 1.40]. `--severity low`(또는 mild, ×0.55)는 이번 강화 이전의 기본 강도에 가깝고, `--spec mild`는 예전 11종 구성 그대로입니다. `--severity high`는 ×1.35.

512 기준, 기본 설정으로 만든 140개 왜곡 샘플: 평균 최대 변위 ≈ **11.2px** (이전 ≈ 5.9px, 약 1.9배), 최대 ≈ **31px**, 얼굴 영역 평균 변위 ≈ 3.4px.

### 구현 (하나의 dense field + 한 번의 remap)
- 복원 flow `d`(y 격자 위에서 정의): "y의 p 위치 특징이 x에서 p+d(p)에 나타난다" → `y(p)=x(p+d(p))`, 즉 **flow-U-Net의 정답 타깃이 그대로 d**.
- `d` = 눈/코/입/인중/기울기 등은 가우시안 가중 국소 scale·translate 또는 부위 제어점 회귀, 턱·광대·비대칭·이마는 윤곽 landmark 제어점의 가우시안 커널 회귀(눈·코 등은 고정 anchor)의 합. 제어점에서 멀어지면 0으로 감쇠 → 배경/머리카락 고정.
- remap용 pull map `u = d⁻¹`는 고정점 반복으로 계산(잔차 보통 < 0.03px, 테스트 최대 0.08px). det(I+∇d) ≥ `--min-jac`(0.5) 아니면 field를 0.8배씩 축소(테스트 140샘플 중 2회 축소, 최소 det 0.52).
- 최종: 2× 해상도 크롭에 `cv2.remap` **1회**(INTER_LANCZOS4, BORDER_REFLECT) → INTER_AREA로 다운샘플.
- x의 landmark = `lm_y + d(lm_y)` (해석적, 정확한 대응). 테스트에서 MediaPipe 재검출 vs 해석 랜드마크 오차 0.59% of fw, vs 이동 안 한 lm_y는 1.33% — 왜곡이 랜드마크를 실제로 의미 있게 옮긴다는 뜻입니다.

## Blur 전략
resampling은 보간 커널 때문에 **완전히 없앨 수는 없고** 최소화만 가능합니다(소수점 이동 위치마다 약간 부드러워짐; 변위 0인 배경은 그대로라 "얼굴 영역만 살짝 흐림"이 단서가 됨). 그래서 3겹으로 대응:
1. **한 번의 고품질 remap + supersample**(`--supersample 2`, 기본): 2× 해상도에서 warp 후 INTER_AREA로 줄임 → 보간 흐림이 평균 소거. 측정(얼굴 영역 Laplacian 분산 x/y): supersample 1 → 0.886(11% 흐림 단서), **supersample 2 → 0.994**.
2. **Option A (기본 ON, `--gt-resample`/`--no-gt-resample`)**: GT y와 identity 쌍 입력에도 얼굴 영역 한정의 아주 작은(σ=`--gt-jitter-px` 0.5px) 부드러운 랜덤 remap(같은 보간)을 적용 → "resample됨 = 왜곡됨" 단서 제거.
   대가: y가 x를 flow로 되돌린 결과와 정확히 같지는 않음(PSNR 46dB → ~34dB). 정확한 flow 타깃이 더 중요하면 supersample 2에서는 A 없이도 선명도 비 0.994라 `--no-gt-resample`도 선택 가능.
3. **Option B (기본 ON, `--degrade`/`--no-degrade`)**: x에만(identity 쌍 포함) 기하 왜곡과 독립으로 랜덤 열화 — gaussian blur σ0.3–1.3(p.5), unsharp(p.25), noise σ1–4(p.3), JPEG q55–95(p.4). 타깃 y는 깨끗 → 모델이 blur/노이즈를 "무시"하도록 학습.
   (이때 x/y 선명도 비는 ≈0.76로 의도적으로 낮아짐.) 메타에 `degradation`으로 기록되어 필요하면 필터/분석 가능.
추가 팁: flow(변위장) 방식 U-Net이면 출력 텍스처가 x에서 오므로, 손실을 약간 blur한 영상(또는 LPIPS/identity/landmark 위주)에서 계산하면 blur에 더 둔감해집니다.

## GT(셀럽 헤드샷) 구하기
`select_celebahq_subset.py`: CelebA-HQ에서 **정면(yaw 필터) + identity 중복 없는** 1000장 선택 + `identity_map.txt` 생성(실제 CelebA-HQ 파일로는 미테스트, 가짜 매핑으로 로직만 검증).
```bash
python select_celebahq_subset.py --hq-dir CelebAMask-HQ/CelebA-HQ-img --mapping CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt \
   --identity identity_CelebA.txt --out celeb1000 -n 1000
python generate_dataset.py --input celeb1000 --identity-map celeb1000/identity_map.txt --output dataset
```
(CelebA-HQ는 identity당 평균 ~3장 → 1000 identity 뽑기 충분. 1000장이 모두 다른 사람이면 split 후 test는 "처음 보는 사람" 보장.)

## 알려진 한계
- 얼굴 1개짜리 정면 사진만 처리, 안경/모자/가림 필터 없음(원하면 CelebA attribute `Eyeglasses`, `Wearing_Hat` 등으로 사전 필터).
- 왜곡 분포(σ, 가중치)는 직접 정한 값이라 "실제 사람 간 차이"와 일치한다는 보장 없음 → `--spec`로 조정, preview로 확인. 예전처럼 약하게 쓰려면 `--severity low` 또는 `--spec mild`.
- 정밀한 GT 정렬(landmark)은 MediaPipe 검출 오차(≈0.4% 얼굴너비)를 포함.


## 학습 (flow U-Net, 성형 시뮬레이션)

목표는 픽셀을 새로 그리는 게 아니라 **기하만 바꾸고 피부·조명·점은 그대로** 두는 것입니다. 그래서 기본 모델은 U-Net이 **복원 flow** `d`를 출력하고, `ŷ(p) = x(p + d(p))`로 입력을 warp합니다. 생성기가 저장하는 flow와 같은 규약입니다.

### 구조
- **FlowUNet (기본):** 인코더–디코더 U-Net + skip. 출력 2채널, `tanh * max_disp`로 변위를 제한. `grid_sample`(bilinear, border/reflection)로 `x`를 warp.
- **Refine head (기본 켜짐):** warp된 이미지에 가벼운 residual conv 3층(최대 ±0.3)을 더합니다. 아래 "열화 데이터" 항을 보세요.
- **PixelUNet (`--model pixel`):** 비교용 베이스라인. `x + tanh(residual)`로 이미지를 직접 수정합니다. 텍스처가 바뀔 수 있어 성형 시뮬레이션에는 비추천.
- **Landmark-conditioned (`--landmark-cond`):** 입력 x의 랜드마크 가우시안 히트맵 21장을 채널로 붙여 기하를 더 명시적으로 줍니다. 제안서의 비교 실험용.
- 기본 폭 `base_ch=32`, depth 4, GroupNorm. Mac에서도 돌아가게 작게 잡았습니다. `--base-ch 64`로 키울 수 있습니다.

### 손실 (기본 가중치)
| 항 | λ | 내용 |
|---|---|---|
| L1 | 1.0 | 최종 출력 vs y. 기본은 얼굴 영역 소프트 마스크로 가중 |
| L1_warp | 0.25 | refine가 켜져 있을 때만, warp 결과 vs y (기하는 flow가 담당) |
| perceptual | 0.05 | VGG16 relu1_2 + relu2_2의 L1 (torchvision). 없으면 자동으로 끔 |
| flow | 0.1 | 저장해 둔 GT flow와의 L1 (픽셀 단위) |
| TV | 0.05 | flow 공간 기울기 (부드럽게, 접힘 완화) |
| landmark | 0.05 | `lm_y + d(lm_y)` ≈ `lm_x` (생성기 규약과 동일) |
| identity | 0.0 | `1 - cosine` (facenet-pytorch InceptionResnetV1, vggface2). 의존성이 없으면 자동으로 끔 |

### x 열화(degrade)를 어떻게 다룰지
생성기 기본값은 입력 x에 blur/JPEG/노이즈를 넣습니다. **flow만 있는 모델은 기하만 고치고 화질은 x 그대로**라서, 깨끗한 y에 대한 L1/perceptual이 "열화 제거"를 요구하게 됩니다. 성형 시뮬레이션의 목표는 기하이므로:

1. **flow 모델 학습용 데이터는 `--no-degrade`로 만드는 것을 추천합니다.** warp 규약 검사(아래)도 이 설정에서 PSNR이 가장 높습니다.
2. 이미 열화 데이터로 만들었거나, 화질 나쁜 셀카까지 보정하고 싶다면 **refine head를 켜 두세요(기본).** 기하(flow + landmark + flow L1)와 화질(refine의 L1/perceptual)이 나뉩니다. 추론에서 성형만 원하면 `infer.py --no-refine`.
3. GT 쪽의 미세 remap(`--gt-resample`)은 warp(x, GT flow)가 y와 완전히 같아지지 않게 만듭니다. flow 감독이 중요하면 생성 시 `--no-gt-resample`도 고려하세요.

### 실행 (Mac / Apple Silicon 포함)
장치는 `cuda > mps > cpu` 순으로 자동 선택됩니다 (`--device auto|cuda|mps|cpu`).

```bash
# 프로젝트 루트(generate_dataset.py 와 train/ 이 보이는 곳)에서
source .venv/bin/activate
python -m pip install -r requirements.txt
# Apple Silicon: 공식 휠이 MPS를 포함합니다. 필요하면
#   PYTORCH_ENABLE_MPS_FALLBACK=1
# 를 켜 두세요 (device.py가 auto일 때 자동으로 설정합니다).

# 데이터는 가능하면 열화 없이
python generate_dataset.py --input celeb_images/ --output dataset/ -k 5 --save-flow --no-degrade

python train/train.py --data dataset/ --out runs/flow --size 256 --batch 8 --epochs 30
# 비교 실험
python train/train.py --data dataset/ --out runs/pixel --model pixel --size 256
python train/train.py --data dataset/ --out runs/flow_lm --landmark-cond --size 256

python train/evaluate.py --ckpt runs/flow/best.pt --data dataset/ --split test --out-dir runs/flow/eval
python train/infer.py --ckpt runs/flow/best.pt --input photo.jpg --strength 1.2 --out-dir infer_out
```

이어서 학습하려면 `--resume runs/flow/last.pt`. TensorBoard는 `tensorboard --logdir runs/flow/tb`.
샘플 그리드(x | pred | y | flow 색상)는 `runs/.../samples/step_XXXXXX.png`에 저장됩니다.

추론 `--strength`는 flow에 곱합니다. 0은 변화 없음, 1은 학습된 크기, 1.5~2는 과하게(효과가 약할 때 키우기 좋음). `--no-paste`면 정렬된 크롭만 저장하고, 기본은 원본 프레임에 다시 붙입니다.

랜드마크 손실을 쓰는 동안에도 좌우 flip 증강은 됩니다. MediaPipe 478점의 좌우 대응은 공식 3D canonical 모델의 x-반사로 만들었습니다.

### 권장 하이퍼파라미터
- 해상도 **256**으로 시작하는 것을 권합니다. 512는 `--size 512 --max-disp 80 --batch 2~4`.
- Mac 16GB: 256 / batch 4~8 / `base_ch 32`. 메모리 부족이면 batch 2, `--workers 0`.
- 학습률 2e-4, AdamW, cosine (200 step warmup). AMP는 CUDA에서 기본 켜짐, MPS는 기본 꺼짐(`--amp on`으로 시도 가능).
- 70k 쌍을 한 번에 돌리기보다, 먼저 1000 identity / ~5.5k 쌍으로 프로토타입 하는 것을 권합니다.

### 학습 시간 (정직한 추정)
기기와 batch에 따라 크게 달라집니다. 아래는 **대략적인 범위**입니다.

| 규모 | 기기 | 해상도 / batch | 30 에폭 |
|---|---|---|---|
| 5.5k 쌍 (GT 1000, k=5) | Apple Silicon MPS | 256 / 8 | 약 1–3시간 |
| 5.5k 쌍 | CUDA (RTX 클래스) | 256 / 16 | 약 30–90분 |
| 5.5k 쌍 | CPU만 | 256 / 4 | 반나절 이상, 비현실적 |
| ~70k 쌍 (GT 13.8k) | MPS | 256 / 8 | 약 12–36시간 (20에폭이면 그 2/3) |
| ~70k 쌍 | CUDA | 256 / 16 | 약 6–16시간 |

첫 실행은 `--steps 500`으로 손실이 내려가는지만 확인하세요. `train/check_convention.py --data dataset/`으로 flow 규약도 먼저 검사할 수 있습니다.

### 한계
- 성형 효과는 학습한 왜곡의 역방향(인중·코 짧게, 턱·콧볼 좁게, 눈꼬리 올리기 등)뿐입니다. 피부 질감, 주름, 헤어라인 이식, 특정 연예인 닮게 만들기는 이 단계에 없습니다.
- 정면 근처 얼굴에 최적화돼 있습니다. 추론은 `--max-yaw` 기본이 느슨하지만, 강한 측면은 아티팩트가 날 수 있습니다.
- 일반인 얼굴에서의 효과는 약할 수 있습니다. 그때는 `--strength`를 1.5–2로 키워 보세요.
- identity loss는 기본 꺼져 있고, `facenet-pytorch`가 설치돼야 켤 수 있습니다 (`--identity 0.1`).
