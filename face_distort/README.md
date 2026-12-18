# face_distort — 셀럽 GT → 현실적인 미세 왜곡 x 데이터셋 생성기

셀럽 사진 y(정답)에서 "있을 법한" 미세 왜곡 x = D(y; d)를 만들어 (x, y) 쌍을 자동 생성합니다.
flow U-Net G(x) ≈ y 학습용입니다. 왜곡은 실제 사람 얼굴로 보이는 강도이면서 매력도가 분명히 떨어지도록 설계했습니다.
데이터셋 버전: DATASET_VERSION = "1.0" (meta JSON, manifest.csv, config.json에 기록).

## 설치
```bash
pip install -r requirements.txt          # face_landmarker.task 모델은 없으면 자동 다운로드 (models/ 에 동봉)
python tests/test_spec.py                # 테스트 (아래 "테스트" 참고)
```
Python 3.12 64-bit 권장 (Windows 포함).

## 왜곡 설정은 한 곳에만 있습니다
- 축별 확률 p, σ, 방향(mode), 반대쪽(reverse_frac / reverse_scale), narrow_frac 등은 **fdlib/distortions.py 의 DEFAULT_SPEC** 에 최종 값으로 들어 있습니다. 여자 모델과 --gender all 은 DEFAULT_SPEC 그대로 씁니다.
- 남자 모델은 DEFAULT_SPEC 위에 **MALE_SPEC_OVERRIDES** 를 덮고 **MALE_EXTRA_AXES**(jaw_rounding, hairline_recede, jowl_sag)를 추가합니다. override 값이 None인 키는 지웁니다(예: 남자 코·턱 길이는 반대쪽 없음).
- 이 외에 명령줄 인자나 별도 표로 spec을 바꾸는 경로는 없습니다. 값을 바꾸려면 DEFAULT_SPEC(또는 남자는 MALE_SPEC_OVERRIDES)의 한 줄을 고치세요.
- 여자 realism clip은 chin_tip / chin_jut 특징에 FEMALE_CHIN_FEAT_STATS 를 씁니다(턱 길이 왜곡이 클립에 먹히지 않게).

### mode
| mode | 뜻 |
|---|---|
| pos / neg | 한쪽(못생긴 쪽)만. reverse_frac가 있으면 그 비율만큼 반대쪽을, 못생긴 쪽 최대 × reverse_scale 까지 |
| bias_pos | 양쪽, narrow_frac 만큼 음(좁아짐) 쪽, 양쪽 최대 같음 |
| bimodal / signed | 양쪽 모두 어색한 항목 |

### 축 표 (natural, sigma-scale 0.30 기준 데이터셋 최대값)
| 축 | 여자 (= 기본) | 여자 최대 (−/+) | 남자 (다른 것만) |
|---|---|---|---|
| `eye_width` | p 0.5, σ 0.4, neg, 반대 0.4×1 | -0.2760 / +0.2760 | p 0.5, σ 0.4, neg, 반대 0.3×0.55 |
| `eye_opening` | p 0.5, σ 0.4, neg, 반대 0.4×1 | -0.2760 / +0.2760 | p 0.5, σ 0.4, neg, 반대 0.25×0.5 |
| `eye_size` | p 0, σ 0.09, neg | -0.0621 / +0.0000 |  |
| `eye_tilt` | p 0.4, σ 0.05, pos | +0.0000 / +0.0345 |  |
| `eye_tilt_asym` | p 0.2, σ 0.034, pos | +0.0000 / +0.0235 |  |
| `eye_distance` | p 0.32, σ 0.028, pos | +0.0000 / +0.0193 | p 0.32, σ 0.028, bias_pos, narrow 0.35 |
| `eye_vertical` | p 0.35, σ 0.08, signed | -0.0552 / +0.0552 |  |
| `eye_asym_shift` | p 0.2, σ 0.036, signed | -0.0248 / +0.0248 |  |
| `eye_asym_scale` | p 0.2, σ 0.16, neg | -0.1104 / +0.0000 |  |
| `eye_asym_opening` | p 0.2, σ 0.18, neg | -0.1242 / +0.0000 |  |
| `brow_eye_gap` | p 0.4, σ 0.024, neg | -0.0166 / +0.0000 | p 0.35, σ 0.024, pos |
| `brow_tilt` | p 0.35, σ 0.018, pos | +0.0000 / +0.0124 |  |
| `brow_arch` | p 0.22, σ 0.014, pos | +0.0000 / +0.0097 | p 0.22, σ 0.014, neg |
| `nostril_width` | p 0.4, σ 0.1, pos, 반대 0.4×1 | -0.0690 / +0.0690 | p 0.4, σ 0.1, pos |
| `nose_length` | p 0.4, σ 0.035, pos, 반대 0.4×1, heavy tail | -0.0568 / +0.0568 | p 0.4, σ 0.035, pos, heavy tail |
| `nose_tip_width` | p 0.25, σ 0.09, pos, 반대 0.4×1 | -0.0621 / +0.0621 | p 0.25, σ 0.09, pos |
| `nose_bridge_width` | p 0.25, σ 0.035, pos, 반대 0.4×1 | -0.0242 / +0.0242 | p 0.25, σ 0.035, pos |
| `nose_vertical` | p 0.3, σ 0.033, pos | +0.0000 / +0.0228 |  |
| `nose_deviate` | p 0.3, σ 0.05, pos, heavy tail | +0.0000 / +0.0600 |  |
| `nose_axis_tilt` | p 0.55, σ 0.045, pos | +0.0000 / +0.0311 |  |
| `nose_ala_asym` | p 0.2, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `midface_length` | p 0.3, σ 0.023, pos | +0.0000 / +0.0159 |  |
| `philtrum_length` | p 0.35, σ 0.048, pos | +0.0000 / +0.0331 |  |
| `mouth_width` | p 0.28, σ 0.1, neg | -0.0690 / +0.0000 |  |
| `lips_thin` | p 0.22, σ 0.16, pos | +0.0000 / +0.1104 |  |
| `upper_lip_thin` | p 0.28, σ 0.15, pos | +0.0000 / +0.1035 |  |
| `lower_lip_thin` | p 0.26, σ 0.15, pos | +0.0000 / +0.1035 |  |
| `mouth_corner_droop` | p 0.4, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `mouth_corner_asym` | p 0.2, σ 0.04, signed | -0.0276 / +0.0276 |  |
| `mouth_tilt` | p 0.55, σ 0.05, signed | -0.0345 / +0.0345 |  |
| `mouth_shift` | p 0.5, σ 0.05, signed | -0.0345 / +0.0345 |  |
| `upper_lip_asym` | p 0.5, σ 0.05, pos | +0.0000 / +0.0345 |  |
| `mouth_vertical` | p 0.45, σ 0.018, pos | +0.0000 / +0.0124 |  |
| `jaw_width` | p 0.5, σ 0.038, bimodal | -0.0262 / +0.0262 | p 0.5, σ 0.038, bias_pos, narrow 0.5 |
| `chin_length` | p 0.4, σ 0.1, pos, 반대 0.4×1 | -0.0690 / +0.0690 | p 0.4, σ 0.1, bias_pos, narrow 0.5 |
| `chin_tip_length` | p 0.4, σ 0.1, pos, 반대 0.4×1 | -0.0690 / +0.0690 | p 0.4, σ 0.1, bias_pos, narrow 0.5 |
| `chin_protrusion` | p 0.5, σ 0.1, pos, heavy tail | +0.0000 / +0.1621 | p 0.25, σ 0.1, pos, heavy tail |
| `chin_width` | p 0.42, σ 0.03, pos, 반대 0.4×1 | -0.0207 / +0.0207 | p 0.4, σ 0.03, bias_pos, narrow 0.55 |
| `gonial_angle` | p 0.35, σ 0.05, pos | +0.0000 / +0.0345 | p 0.35, σ 0.05, bias_pos, narrow 0.55 |
| `flat_jawline` | p 0.28, σ 0.5, pos | +0.0000 / +0.0362 | p 0.15, σ 0.5, pos |
| `cheek_width` | p 0.4, σ 0.028, bias_pos, narrow 0.4 | -0.0193 / +0.0193 | p 0.4, σ 0.028, bias_pos, narrow 0.12 |
| `cheek_drop` | p 0.28, σ 0.024, pos | +0.0000 / +0.0166 |  |
| `cheekbone_pointed` | p 0.35, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `cheekbone_protrusion` | p 0.35, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `cheekbone_prominence` | p 0, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `cheek_puff` | p 0.5, σ 0.034, pos | +0.0000 / +0.0235 |  |
| `lower_face_scale` | p 0.3, σ 0.05, pos, 반대 0.4×1 | -0.0345 / +0.0345 | p 0.3, σ 0.05, bias_pos, narrow 0.4 |
| `double_chin` | p 0.4, σ 0.05, pos, heavy tail | +0.0000 / +0.0811 |  |
| `face_asymmetry` | p 0.2, σ 0.018, pos | +0.0000 / +0.0124 |  |
| `brow_height_asym` | p 0.55, σ 0.022, signed | -0.0152 / +0.0152 |  |
| `chin_shift` | p 0.55, σ 0.018, signed | -0.0124 / +0.0124 |  |
| `forehead_height` | p 0.5, σ 0.065, pos, heavy tail, profile shift | +0.0000 / +0.1054 | p 0.5, σ 0.078, pos, heavy tail, profile shift |
| `forehead_width` | p 0.7, σ 0.038, pos, heavy tail | +0.0000 / +0.0616 |  |
| `face_width` | p 0.55, σ 0.048, bias_pos, narrow 0.4, heavy tail | -0.0362 / +0.0362 |  |
| `face_length` | p 0.35, σ 0.048, pos | -0.0331 / +0.0331 | p 0.35, σ 0.048, bias_pos, narrow 0.3 |
| `face_thirds` | p 0.35, σ 0.04, pos | +0.0000 / +0.0276 |  |
| `face_lf_warp` | p 0, σ 0.004, pos | +0.0000 / +0.0028 |  |
| `ordinary_dev` | p 0.55, σ 0.22, pos | +0.0000 / +0.1518 |  |
| `jaw_rounding` | — | — | p 0.35, σ 2, pos (남자 전용) |
| `hairline_recede` | — | — | p 0.35, σ 0.1, pos (남자 전용) |
| `jowl_sag` | — | — | p 0.25, σ 0.065, pos (남자 전용) |

p는 축마다 독립 Bernoulli 확률입니다(natural에서 p>0 인 축 55개; 단 희소 샘플은 아래 "샘플 구성"). 최대값은 axis_sample_max 와 같은 식(세기 배율 전, realism clip 전)입니다. face_width 는 비대칭 티어에서 더 커질 수 있습니다(WIDTH_ASYM_AMT_MAX).

## 생성 (generate_dataset.py)
```bat
python face_distort\generate_dataset.py --input dataset\gt_faces\celeb_female_8k --output dataset\dataset_female ^
    --gender female --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt --severity natural ^
    -k 4 --limit 3000 --id-fraction 0.05 --save-flow --no-degrade --workers 8 --resume
```
- --gender male|female|all: CelebA Male 속성으로 필터하고 그 성별의 spec을 씁니다. attr 파일이 없어도 폴더가 이미 나뉘어 있으면 이 값으로 태그만 붙입니다.
- --severity natural(기본, 권장): 모든 축이 자기 p로 켜지고 세기는 연속 랜덤, --sigma-scale 0.30, realism clip 2.75σ(CelebA ordinary 표준편차), Jacobian det ≥ 0.5 가드. 샘플마다 전체 세기 배율을 연속으로 고르고(STRENGTH_RANGE 0.12~1.03), 30%의 샘플은 축 1~3개만 켭니다(SPARSE_FRAC). 자세한 값은 아래 "샘플 구성"(--no-tiers 는 배율 자체를 끔. --tier-probs / --tier-scales 는 STRENGTH_MODE="tiers" 일 때만).
- ugly / mixed / dramatic / low / high / 숫자 severity도 같은 spec을 씁니다(세기와 고르는 방식만 다름).
- --id-fraction(기본 0.05): 전체 쌍 중 x = y identity 쌍 비율.
- --path-fracs 0.6,0.3,-0.2 (옵트인): 같은 필드를 t배 한 중간 샘플(kind=path)도 씁니다. t<0 은 GT를 지나 반대쪽.
- --pose3d --min-yaw-deg / --max-yaw-deg: 돌린 얼굴(10–45°)을 정면화 → 왜곡 → 원래 각도로 되돌립니다. --far-side-mode foreshorten(기본) | uniform, --no-far-damp.
- 기타: -k, --size 512, --supersample 2, --seed, --workers, --limit, --resume, --identity-map, --save-flow, --flow-res, --degrade/--no-degrade, --gt-resample/--no-gt-resample.
- 랜덤은 np.random.default_rng([seed, 이미지 인덱스]) 라 worker 수와 무관하게 비트 단위로 재현됩니다.

### 샘플 구성 (희소 샘플 / 세기) — fdlib/distortions.py 상수
CLI 인자가 아니라 distortions.py 의 상수만 바꿉니다(natural 에만 적용).

| 상수 | 기본 | 뜻 |
|---|---|---|
| SPARSE_FRAC | 0.30 | 이 확률로 한 샘플에 축을 1~3개만 켭니다. 0 이면 끔(전부 예전처럼 모든 축 Bernoulli) |
| SPARSE_N | (1, 3) | 켜는 축 수, 균등 정수 |
| SPARSE_EXCLUDE_AXES | ordinary_dev, face_lf_warp | 희소 샘플의 후보에서 뺄 축(여러 축 묶음/전역 노이즈) |
| SPARSE_WIDTH_ASYM_PROB | 0.0 | 희소 샘플의 face_width 좌우 비대칭 확률 |
| STRENGTH_MODE | "continuous" | "continuous": 연속 배율, "tiers": 예전 almost/slight/strong 3단계(1/3씩) |
| STRENGTH_RANGE | (0.12, 1.03) | 연속 배율 범위(이미 realism clip 된 필드에 곱함) |
| STRENGTH_POWER | 0.7 | 1 = 균등. 1보다 작으면 센 쪽으로 쏠림(예 0.5) |
| STRENGTH_ASYM_MIN | 0.45 | 폭 비대칭 샘플의 최소 배율(비대칭이 안 보이는 것을 막음) |
| STRENGTH_BUCKETS | almost <0.40, slight <0.85, strong | manifest severity_tier 이름 경계(tier_scale 은 실제 배율) |

- 희소 샘플은 spec 의 p 를 가중치로 축을 뽑고(flat_jawline 같은 independent_p 축, 남자 전용 축 포함), 뽑힌 축이 직접 쓰지 않는 것은 끕니다: region_morph, ordinary_pca / ordinary_dev, face_lf_warp, face_width 와 face_length 의 가로세로 coupling(wh_couple), 랜덤 폭 비대칭. face_width 의 width_follow 는 남깁니다. 값이 0 이 된 축은 active 에서 빼고, 전부 0 이면 다시 뽑습니다. meta 의 params 에 "sparse": true 가 들어갑니다.
- 연속 배율은 STRENGTH_POWER 0.7 로 센 쪽으로 조금 쏠린 분포입니다(1 이면 균등). flat_jawline 은 샘플값이 늘 상한(FLAT_JAW_AMT_MAX)이지만 이 배율이 곱해져 적용 세기가 0.12~1.03배로 퍼집니다.
- 예전 동작: SPARSE_FRAC = 0.0, STRENGTH_MODE = "tiers" 로 두면 예전과 비트 단위로 같은 샘플이 나옵니다.

### 출력 구조
```
dataset/gt/<gt_id>.png                 정답 y (정렬·크롭, GT당 1장)
dataset/x/<gt_id>_d00..dK-1.png        왜곡 입력 x   /   <gt_id>_i00.png : identity 쌍 입력   /   _dNNpM : path 샘플
dataset/meta/<sample_id>.json          샘플링된 파라미터, severity_tier, tier_scale, landmarks_y / landmarks_x, 정렬행렬, Jacobian, dataset_version
dataset/flow/<sample_id>.npy           (--save-flow) 복원 flow d, float16, 단위 = 출력 픽셀, y(p) = x(p + d(p))
dataset/manifest.csv                   sample_id, gt_id, identity_id, kind, 경로, active, severity, split, gender, ...
dataset/skipped.csv                    얼굴 없음 / 여러 명 / 옆얼굴 / 패딩 과다 / 읽기 오류
dataset/config.json                    인자, 실제 사용한 spec, 상수, 코드 해시
```
split은 identity 기준입니다(같은 사람은 한 split에만).

### 얼굴 구조와 필드
- MediaPipe FaceLandmarker 478점(fdlib/landmarks.py::GROUPS). 두 홍채로 roll·스케일 정렬 후 랜드마크를 다시 검출합니다. 이마 상단은 메쉬 위로 외삽합니다(forehead_points).
- 복원 flow d 는 y 격자에서 정의: y(p) = x(p + d(p)). 축별 국소 필드를 합친 하나의 dense field를 만들고, 축 그룹별 realism clip → 세기 배율 → Jacobian 가드 순으로 줄입니다.
- 렌더링: pull map u = d⁻¹(고정점 반복) 으로 2× 크롭에 cv2.remap 1회(LANCZOS4) → INTER_AREA 다운샘플. x 랜드마크 = lm_y + d(lm_y).

### Blur 단서 줄이기
1. --supersample 2(기본): 2× 해상도에서 warp 후 축소. 얼굴 영역 선명도 비 x/y ≈ 0.99.
2. --gt-resample(기본 켜짐): y와 identity 입력에도 얼굴 영역 한정 0.5px 미세 remap. flow 감독이 중요하면 --no-gt-resample.
3. --degrade(기본 켜짐): x에만 blur / unsharp / noise / JPEG. flow 모델 학습용은 --no-degrade 권장.

## GT 고르기 (select_celebahq_subset.py)
```bat
python face_distort\select_celebahq_subset.py --hq-dir CelebAMask-HQ\CelebA-HQ-img --mapping CelebA-HQ-to-CelebA-mapping.txt ^
    --identity identity_CelebA.txt --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt ^
    --gender female --attractive --out dataset\gt_faces\celeb_female_8k -n 8000 --copy
```
성별당 GT 5k–10k 권장. unique identity가 모자라면 --max-per-identity 2 또는 --max-yaw 0.25. 돌린 얼굴은 --yaw-deg 10 45.

## 미리보기 / 측정
```bat
:: 축 하나(또는 그룹)를 데이터셋 최대값으로
python face_distort\preview_distortions.py --input dataset\gt_faces\celeb_female_8k --out preview\chin --force-axis chin --isolate --force-max --limit 12 --gender female
:: 모든 축을 동시에 최대값으로 (못생긴 쪽 / 반대쪽)
python face_distort\preview_distortions.py --input dataset\gt_faces\celeb_female_8k --out preview\all_max --all-axes --direction default --limit 12 --gender female
:: 실제 데이터셋 샘플
python face_distort\preview_distortions.py --input dataset\gt_faces\celeb_female_8k --out preview\natural --with-natural --limit 16 --gender female --seed 1
:: 여자 natural 파이프라인의 턱 길이 / 턱 너비 / 눈 크기 실제 변위 분포 (정면 메쉬, N=2000)
python face_distort\measure_chin.py face_distort 2000 512
```
flat_jawline 만 보려면 --force-axis flat_jawline --isolate --force-max.

## 학습 (train/)
기본 모델은 FlowUNet: U-Net이 복원 flow를 출력하고 ŷ(p) = x(p + d(p)) 로 입력을 warp합니다(생성기 규약과 동일). 가벼운 refine head(기본 켜짐), 비교용 --model pixel, --landmark-cond 가 있습니다.

| 손실 | λ | 내용 |
|---|---|---|
| L1 | 1.0 | 최종 출력 vs y (얼굴 소프트 마스크 가중) |
| L1_warp | 0.25 | refine 켜짐일 때 warp 결과 vs y |
| perceptual | 0.05 | VGG16 relu1_2 + relu2_2 |
| flow | 0.05 | 저장된 GT flow와의 L1 |
| TV | 0.025 | flow 기울기 |
| landmark | 0.05 | lm_y + d(lm_y) ≈ lm_x |
| identity | 0.0 | facenet-pytorch가 있을 때만 |

```bat
cd C:\Users\window\workspace\celeb-warp
.venv\Scripts\activate

:: 이어서 학습 (가중치만 불러옴)
python face_distort\train\train.py --data dataset\dataset_female --out runs\flow_female --size 256 --batch 32 --epochs 40 --patience 8 --device cuda --max-disp 64 --gender female --init runs\flow_female_prev\best.pt
:: 처음부터
python face_distort\train\train.py --data dataset\dataset_female --out runs\flow_female_scratch --size 256 --batch 32 --epochs 60 --patience 8 --device cuda --max-disp 64 --gender female

python face_distort\train\evaluate.py --ckpt runs\flow_female\best.pt --data dataset\dataset_female --split val --gender female --batch 16 --device cuda --out-dir runs\flow_female\eval
python face_distort\train\infer.py --ckpt runs\flow_female\best.pt --input infer_input --out-dir infer_out --strength 1.3 --adapt --device cuda
```
- --data 는 여러 폴더를 받고 --data-weights 로 비율을 줄 수 있습니다. 여러 데이터셋을 한 폴더로 묶으려면 merge_datasets.py.
- best.pt 는 val PSNR이 오를 때만 저장. --resume 은 optimizer/step까지, --init 은 가중치만.
- 남/여는 따로 생성하고 따로 학습합니다(--gender male, runs\flow_male ...).
- 512 학습은 --size 512 --max-disp 128 --batch 4~8.

### 재귀 안정화용 self-correction 쌍 (make_selfcorr_pairs.py)
학습된 모델을 기존 쌍에 1..K번 연속 적용한 결과를 입력으로, 같은 GT를 정답으로 하는 쌍을 만듭니다(identity 행 포함: 이미 괜찮은 얼굴은 더 바꾸지 않도록).
```bat
python face_distort\make_selfcorr_pairs.py --ckpt runs\flow_female\best.pt --data dataset\dataset_female --out dataset\selfcorr_female --passes 1,2,3 --device cuda
python face_distort\train\train.py --data dataset\dataset_female dataset\selfcorr_female --data-weights 1.0 0.3 --out runs\flow_female_sc --size 256 --batch 32 --epochs 30 --patience 8 --device cuda --max-disp 64 --gender female --init runs\flow_female\best.pt
```

### Mac / Apple Silicon
장치는 cuda > mps > cpu 순으로 자동 선택(--device auto). Mac 16GB는 256 / batch 4~8 / base_ch 32 권장. TensorBoard: tensorboard --logdir runs/flow/tb.

### Windows 메모
- config.yaml 등은 utf-8로 읽습니다. DataLoader worker 기본 0, 평가도 --workers 0 이 안전합니다.
- --attr-file 은 CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt 처럼 폴더까지 적어야 합니다.
- 업데이트 zip은 프로젝트 루트에서 압축을 풀어 덮어씁니다.

## 테스트
```bat
python face_distort\tests\test_spec.py
python face_distort\tests\test_sampling.py
python face_distort\tests\test_male.py
python face_distort\tests\test_paths.py
python face_distort\tests\test_preview_direction.py
python face_distort\tests\test_selfcorr.py
python face_distort\tests\test_infer_fullres.py
python face_distort\tests\test_sparse.py
```
(pytest 가 있으면 python -m pytest face_distort\tests 도 됩니다.)

## 한계
- 얼굴 1개 정면(또는 --pose3d 로 45°까지)만 처리합니다. 45° 이상은 MediaPipe 랜드마크가 무너집니다. 깊이 방향 변화(주걱턱, 코 높이)는 2D 변위로만 표현됩니다.
- σ와 p는 손 설계 + realism clip입니다. 실제 인구 공분산과 같다는 보장은 없습니다(estimate_ordinary_dev.py 로 CelebA Attractive=-1 통계를 넣으면 클립이 그 분포를 씁니다).
- 성형 효과는 학습한 왜곡의 역방향뿐입니다. 피부 질감·주름은 다루지 않습니다. 추론 --strength 는 1.2–1.5 권장.
