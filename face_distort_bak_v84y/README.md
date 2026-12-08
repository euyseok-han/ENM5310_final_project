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
주요 옵션: `-k`(GT당 왜곡 변형 수. **GT를 8k로 늘리면 k=3~4**를 권장, 총 쌍 ≈ 25–30k)
`--id-fraction`(전체 쌍 중 x≈y identity 쌍 비율, 기본 **0.05**)
`--severity`(기본 **natural**): 모든 축(p>0, 현재 42개)을 매 샘플에 걸되, 축별 세기는 연속 랜덤입니다. 그 위에 **샘플 전체 세기 티어**가 붙습니다. 약 1/3은 거의 안 변함(`almost` ×U[0.12,0.28]), 1/3은 조금 못생김(`slight` ×U[0.45,0.70]), 1/3은 update7과 같은 많이 못생김(`strong` ×U[0.97,1.03] ≈ 1.0). `--id-fraction`(기본 0.05)의 완전 identity 쌍(x=y)은 이와 별개입니다. 목표는 많이 왜곡하는 게 아니라 **덜 매력적이면서 실제 사람처럼 보이는 것**. 기본 `--sigma-scale 0.30`이 먼저 세기를 정하고, `--realism-clip`(natural 기본 **2.75σ**, CelebA ordinary 표준편차)은 그 위의 캡입니다. 티어 배율은 클립이 끝난 필드 전체에 곱합니다. `--no-tiers`로 끄거나 `--tier-probs` / `--tier-scales`로 바꿀 수 있습니다. `ugly`는 같은 all-on 방식에 세기만 조금 더 세게(티어 없음). `mixed`/`dramatic`은 예전처럼 일부 유형만 고릅니다.
`--gender male|female|all` (CelebA `Male` 속성으로 필터, 성별별 턱/눈썹 방향. `--attr-file`은 보통 `CelebAMask-HQ\\CelebAMask-HQ-attribute-anno.txt`)
`--reverse-frac`(기본 **0**). 데이터 방향 JSON의 부호는 `--use-direction-prior`를 줘야만 적용되고, 기본은 update3 한쪽 방향(눈 작아짐, 콧볼 넓어짐, 성별별 턱/눈썹)입니다. JSON이 있으면 클립 통계(ordinary 표준편차)에만 쓰입니다.
`--size`(기본 512) `--supersample`(기본 2) `--seed` `--workers` `--save-flow` `--identity-map` `--resume` `--limit`.
권장: GT 8000 × k=3 + identity 5% ≈ 2.5만 쌍.

## 출력 구조
```
dataset/gt/<gt_id>.png                 정답 y (정렬·크롭, GT당 1장 — 변형들이 공유)
dataset/x/<gt_id>_d00..dK-1.png        왜곡 입력 x   /   <gt_id>_i00.png : identity 쌍 입력
dataset/meta/<sample_id>.json          샘플링된 d, severity, severity_tier, tier_scale, 열화 파라미터, landmarks_y / landmarks_x (478×2 px), 정렬행렬, Jacobian 등
dataset/flow/<sample_id>.npy           (--save-flow) 복원 flow d, float16 (R,R,2), 단위=출력 픽셀, y(p)=x(p+d(p))
dataset/manifest.csv                   sample_id, gt_id, identity_id, kind(distort|identity), x/y/meta/flow 경로, active, severity, split, gender, severity_tier, tier_scale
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

**기본 방향은 update3 손 설계(한쪽 못생김)** 입니다. 예: 눈 가로는 작아지기만(20%만 커짐), 눈 세로는 작아지기만, 콧볼은 넓어지기만, 입은 내려가기만, 턱은 커지기만. `±`와 **bimodal**은 양쪽이 모두 어색한 항목에만 씁니다. `--gender male|female`이면 **눈썹 간격만** 성별별로 바꿉니다.

- **턱 너비(`jaw_width`)는 성별 공통으로 양방향(bimodal)** 입니다. 평균보다 너무 넓어도, 너무 좁아도 못생긴 쪽으로 두고, 크기는 리얼리즘 클립 안에 머무릅니다.
- **턱끝은 커지는 쪽이 못생김**입니다. `chin_length`와 `chin_width` 모두 커지기만 합니다(남녀 공통).
- **눈썹만 성별이 다릅니다:** 여자는 간격을 좁히고(`brow_eye_gap` −), 남자는 올립니다(+).
- 눈 처짐, 작은 눈(가로/세로 분리), 미간, 코/인중 길이, **콧볼(alae) 확대**, 얇은 입술, 입 하향, 중안부, 짧은 이마, 비대칭, 볼살, 뾰족 광대 / 돌출 광대는 성별 공통입니다.
- **데이터 방향(Attractive±1)은 옵트인입니다.** `--use-direction-prior`를 줘야 `fdlib/direction_prior_{gender}.json`의 부호를 씁니다. 이 파일이 있으면 기본(플래그 없이)으로는 **리얼리즘 클립 통계에만** 쓰고, 부호는 update3를 유지합니다. 이미 돌려 둔 JSON이 있으면 estimate를 다시 할 필요는 없습니다.
- **반대 방향**은 `--reverse-frac`(기본 **0**)로 켭니다. `eye_width`만 축 자체에 20% 반대(커짐)가 들어 있습니다.
- 콧볼 넓어짐/눈 작아짐은 update3 기본으로 잠깁니다. 바꾸려면 `--force-sign`을 쓰세요.
- 광대는 두 축입니다: `cheekbone_pointed`(각진 광대)와 `cheekbone_protrusion`(옆으로 돌출). 예전 `cheekbone_prominence`는 natural에서 꺼 두었습니다.
- `forehead_height`의 update3 기본은 헤어라인 하강(이마 짧아짐, `neg`). 가로는 `forehead_width`.
- `face_lf_warp`(저주파 랜덤 워프)는 natural에서 꺼 두었습니다. 비대칭 계열은 세기를 낮췄습니다.
- `double_chin`은 기본도 있고, 약 22%는 비만 수준의 심한 이중턱 꼬리(`tail=heavy`)가 들어가되, 역시 2.75σ 클립 안에 머무릅니다.
- `--gender all`이면서 attr 파일로 성별이 태깅되면, 이미지마다 눈썹 방향을 적용합니다.

### update6에서 부위별로 나눈 축

한 부위도 여러 독립 축으로 움직입니다. natural에서는 아래를 **전부** 걸고 세기만 다릅니다.

| 부위 | 축 | 방향 | 분포 / 메모 |
|---|---|---|---|
| 눈 | `eye_width` | 작아짐 (20%만 커짐) | 가로 스케일. `reverse_frac=0.20` |
| 눈 | `eye_opening` | 작아짐만 | 세로/눈꺼풀 틈, 가우시안 |
| 눈 | `eye_tilt` | 눈꼬리 처짐만 | 좌우 공통. `eye_tilt_asym`은 한쪽만 추가 |
| 눈 | `eye_distance` | 미간 넓힘 | |
| 눈 | `eye_vertical` | 눈이 조금 내려감 | |
| 코 | `nostril_width` | 콧볼 넓어짐만 | alae 가드 |
| 코 | `nose_length`, `nose_tip_width`, `nose_bridge_width`, `nose_vertical` | 길어짐 / 넓어짐 / 콧대 넓어짐 / 코가 내려감 | |
| 입 | `mouth_vertical` | 입이 내려감만 | |
| 입 | `mouth_width`, `lips_thin`, `upper_lip_thin`, `lower_lip_thin`, `mouth_corner_droop` | 좁아짐 / 얇아짐 / 입꼬리 처짐 | |
| 턱/턱선 | `jaw_width` | **bimodal** (너무 넓거나 너무 좁음) | 현실 범위 안에서만 |
| 턱/턱선 | `chin_length`, `chin_width` | 커지는 쪽만 | 남녀 공통 |
| 턱/턱선 | `gonial_angle` | 각진 턱 | |
| 광대 | `cheekbone_pointed` | 각지고 뾰족한 광대 | 돌출과 **별도 축** |
| 광대 | `cheekbone_protrusion` | 옆으로 튀어나온 광대 | |
| 볼/이중턱 | `cheek_puff`, `double_chin` | 볼살 / 이중턱 | 이중턱은 22% 강한(비만형) 꼬리 |
| 이마/얼굴 | `forehead_height`, `forehead_width`, `face_width`, `face_length`, `lower_face_scale` | 짧은 이마, 얼굴 가로·세로, 하안부 | |
| 눈썹 | `brow_eye_gap`, `brow_tilt`, `brow_arch` | 간격은 성별별, 눈썹 꼬리 처짐, 아치 납작 | |

예전 `eye_size`는 natural에서 꺼 두었습니다. 가로·세로가 따로 샘플링됩니다.

### 예전 대비 방향이 바뀐 항목

| 이름 | 이전 | 지금 |
|---|---|---|
| eye_size | 작아지는 쪽만 (유지) | 작아지는 쪽만. 커지는 샘플 없음 |
| eye_asym_scale | ± (한쪽 눈이 커질 수 있음) | 작아지는 쪽만 |
| philtrum_length | 길어지는 쪽만 (유지) | 길어지는 쪽만 |
| jaw_width | 여자 +, 남자 − | **남녀 공통 bimodal** (너무 넓거나 너무 좁음) |
| chin_length | 기본 ± / 남자 무턱 | **남녀 공통으로 커지는 쪽만** (`chin_width`도 별도 축) |
| brow_eye_gap | 기본 ± | 기본은 눈썹을 내리는 쪽. 여자는 간격↓, 남자는 간격↑ |
| forehead_height | 이마가 높아지는 쪽만 | update3 기본은 헤어라인 하강(짧아짐). 가로는 `forehead_width` |
| nostril_width / 콧볼 | 커지는 쪽만 (유지) | update3 기본은 넓어지는 쪽만, 가드 켜짐 |

### 새로 넣은 종류

| 이름 | 가중치 p | σ | 방향 | 설명 |
|---|---|---|---|---|
| eye_opening | 0.28 | 0.080 | 작아지는 쪽만 | 눈꺼풀 틈(palpebral fissure)이 세로로 짧아짐 |
| nose_bridge_width | 0.35 | 0.055 | 넓어지는 쪽만 | 콧대가 넓고 납작해짐 |
| upper_lip_thin | 0.28 | 0.160 | 얇아지는 쪽만 | 윗입술만 추가로 얇아짐 |
| mouth_corner_droop | 0.40 | 0.022 fw | 처지는 쪽만 | 입꼬리가 내려감 |
| cheek_drop | 0.35 | 0.028 fw | 내려가는 쪽만 | 광대가 낮아짐 |
| **cheekbone_pointed** / **cheekbone_protrusion** | 0.35 | 0.022–0.026 fw | 각짐 / 돌출 각각 + | 뾰족 광대와 돌출 광대를 따로. 예전 prominence는 natural에서 꺼 둠 |
| lower_face_scale | 0.32 | 0.028 | 커지는 쪽만 | 중안부 대비 하안부가 커짐 |
| double_chin | 0.40 | 0.034 fw | 생기는 쪽만 + 강한 꼬리 | 턱밑 조직이 내려·바깥으로. 약 22%는 비만형으로 더 세되 클립 안 |
| face_lf_warp | 0.30 | 0.012 fw | 작은 랜덤 | 얼굴 안만의 부드러운 저주파 왜곡 (다양성). 콧볼이 좁아지면 가드가 보정 |
| **ordinary_dev** | 0.65 | 0.50 | 일반인 편차 쪽만 | 작은 눈·긴 인중·넓은 콧볼·큰 하안부 등이 **상관되어** 같이 움직임. `fdlib/ordinary_dev_prior.json`이 있으면 셀럽 평균 대비 실제 랜드마크 평균+PCA를 쓰고, 없으면 손 설계 묶음을 씁니다. |

CelebA `Attractive=+1` vs `-1` (또는 `--attractive-dir` / `--ordinary-dir`)로 그 prior를 만들려면:

```bat
python face_distort\estimate_ordinary_dev.py --input CelebAMask-HQ\CelebA-HQ-img --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt --gender female --out face_distort\fdlib\ordinary_dev_prior.json --direction-out face_distort\fdlib\direction_prior_female.json -n 800
```

생성 전에 이 JSON을 `fdlib/ordinary_dev_prior.json`에 두면 `ordinary_dev`가 데이터 기반 방향을 섞습니다.

**샘플링:** `--severity natural`(기본)과 tamed `ugly`는 **모든 유형(p>0)을 매 샘플에 적용**하고, 세기만 연속 랜덤입니다. 기본 `--sigma-scale 0.30` 다음에 리얼리즘 클립(**2.75σ**, CelebA ordinary 표준편차, 아주 작은 std는 0.012로 바닥)이 캡으로 동작합니다. `mixed`/`dramatic`만 예전처럼 n개를 고릅니다(mixed 2–6, dramatic 4–8).

| 이름 | 가중치 p | σ | 방향 | 설명 |
|---|---|---|---|---|
| **eye_tilt** | 0.75 | 0.028 fw | 처지는 쪽만 | 눈꼬리(outer canthus)가 처짐 |
| eye_tilt_asym | 0.20 | 0.018 fw | 처지는 쪽만 | 한쪽 눈만 추가로 더 처짐 |
| eye_asym_shift | 0.20 | 0.018 fw | ± | 한쪽 눈만 위/아래 이동 (양쪽 모두 못생김) |
| eye_asym_scale | 0.22 | 0.075 | 작아지는 쪽만 | 한쪽 눈만 축소 |
| eye_distance | 0.28 | 0.032 fw | 넓히는 쪽만 | 미간(눈 사이 거리) 넓힘 |
| eye_width / eye_opening | 0.55 | 0.07 / 0.085 | 가로 축소(20%만 확대) / 세로 축소만 | 예전 `eye_size`를 가로·세로로 분리. natural에서 `eye_size`는 꺼 둠 |
| brow_eye_gap | 0.28 | 0.020 fw | 기본: 내려가는 쪽 / 여자는 간격↓, 남자는 간격↑ | 눈썹–눈 거리. 성별별로 방향이 다름 |
| **nostril_width** | 0.75 | 0.130 | **커지는 쪽만 (강제)** | 콧볼/콧구멍 가로 확대 (세로 0.3배) |
| **nose_length** | 0.72 | 0.030 fw | 길어지는 쪽만 | 코끝·콧날개가 아래로 |
| nose_tip_width | 0.28 | 0.160 | 커지는 쪽만 | 코끝 넓어짐 (bulbous) |
| nose_deviate | 0.22 | 0.026 fw | 좌/우 랜덤 | 콧대가 한쪽으로 휨 |
| midface_length | 0.30 | 0.028 fw | 길어지는 쪽만 | 눈–입 중안부가 길어짐 |
| **philtrum_length** | 0.75 | 0.022 fw | 길어지는 쪽만 | 인중 길어짐 |
| mouth_width | 0.22 | 0.110 | 좁아지는 쪽만 | 입 너비 축소 |
| lips_thin | 0.22 | 0.180 | 얇아지는 쪽만 | 입술을 세로로 축소 |
| **jaw_width** | 0.75 | 0.045 fw | 기본: 커지는 쪽 / 여자는 +, 남자는 − | 턱선(턱 각) |
| chin_length | 0.28 | 0.032 fw | 기본: 길어지는 쪽 / 여자는 긴 턱, 남자는 짧은·무턱 | 턱 길이 |
| cheek_width | 0.18 | 0.028 fw | 커지는 쪽만 | 광대가 바깥으로 넓어짐 |
| **cheek_puff** | 0.60 | 0.038 fw | 살찌는 쪽만 | 광대 아래 볼·턱밑(jowl)이 바깥으로 빵빵해지고, 턱 각이 살짝 둥글어짐 |
| face_asymmetry | 0.28 | 0.028 fw | 한쪽만 | 한쪽 광대·턱선이 넓어지고, 같은 쪽 입꼬리가 처짐 |
| forehead_height | 0.25 | 0.040 fw | 데이터 / fallback 양방향 | 이마 높이(헤어라인). 유의하면 데이터 부호 |
| forehead_width | 0.15 | 0.032 fw | 커지는 쪽만 | 관자놀이 바깥으로 |

강도(severity) 배율을 곱한 뒤 가우시안으로 샘플링합니다. 기본 mixed는 ×U[0.65, 1.40]. `--severity low`(또는 mild, ×0.55)는 이번 강화 이전의 기본 강도에 가깝고, `--spec mild`는 예전 11종 구성 그대로입니다. `--severity high`는 고정 ×1.35. **`--severity dramatic`은 ×U[1.0, 1.9]** (활성 4–8). **`--severity ugly`는 ×U[1.15, 2.05]** (활성 5–10, `ordinary_dev` 포함). 그 다음 **리얼리즘 클립**(`--realism-clip`, 기본 2.5)이 왜곡된 12개 형태 특징이 실제 얼굴 분포의 ±Nσ를 넘지 않게 필드를 줄이고, 이어서 Jacobian `det(I+∇d) ≥ 0.5` 가드가 접힘을 막습니다.

### 리얼리즘 클립과 분포 확인

목표는 “못생긴 **실제 사람**처럼” 보이게 하는 것입니다. 말도 안 되는 비율로 학습하면 일반인 사진 추론이 나빠집니다.

- 기본 prior는 `fdlib/real_face_prior.json`입니다. 정렬된 정면 공식 초상화 29장에서 눈 너비·인중·입 너비·콧볼·턱 길이·턱 각 등 12개 특징의 평균·표준편차를 재고, 이 세트가 실제 인구보다 좁은 점을 반영해 `clip_std = max(1.8×표본σ, 하한)`을 썼습니다. CelebA `Attractive=-1`로 `estimate_ordinary_dev.py`를 돌리면 그 분포로 바꾸는 것이 더 좋습니다.
- 공개 초상화 17명으로 만든 **ugly** 스모크 셋(여자 45 + 남자 40쌍, `--no-degrade --save-flow`, 출력 512, 클립 2.5σ): 활성 왜곡 평균 **6.89**(5–10), severity 평균 1.58(1.17–2.02). 512에서 최대 변위 평균 **20.7px**, p95 **33.6px**, 최대 **42.6px** (256 환산 평균 10.3 / p95 16.8 / 최대 **21.3px**). 약 31%의 샘플이 리얼리즘 클립으로 축소됨(최소 scale 0.29). Jacobian 최소는 모두 0.50 이상(관측 최소 0.51).
- **현실성 검사:** 왜곡 후 랜드마크 특징의 max |z|는 전부 **2.5σ 이내**(85/85, 100%). 특징별로도 2.5σ를 넘는 샘플은 없었습니다. 그림: `realism_check.png`. `--max-disp 64`(256 기준)는 관측 최대의 약 3배로 그대로 충분합니다. 512 학습이면 `--max-disp 128`.

미리보기: `preview_ugly_female.png`, `preview_ugly_male.png` (그리고 `*_diff.png`). 종류별 단독 적용(severity 1.45, +2σ, 같은 클립·Jacobian 가드)은 `distortions_individual_female.png`, `distortions_individual_male.png`. 볼살만 따로 본 것은 `cheek_puff_demo.png`. 이전 dramatic 미리보기(`preview_dramatic_*`)도 남아 있습니다.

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
`select_celebahq_subset.py`: CelebAMask-HQ(~30k, 여자 ~18k, 남자 ~11k)에서 정면(yaw 필터) 부분집합을 고릅니다. **권장은 성별당 셀럽 GT 5k–10k** (예: `-n 8000`)입니다. 같은 얼굴을 k=8로 여러 번 왜곡하기보다, 다른 얼굴이 많을수록 일반화가 좋아집니다. `--gender`, `--attractive`, `--no-eyeglasses`, `--no-hat`을 쓸 수 있습니다.

`--attr-file`의 실제 위치는 `CelebAMask-HQ\\CelebAMask-HQ-attribute-anno.txt`입니다(파일명만 쓰면 못 찾습니다). `--identity`는 선택입니다. unique identity가 8k를 못 채우면 `--max-per-identity 2` 또는 `--max-yaw 0.25`를 쓰거나 `--attractive`를 빼 보세요.

```bash
python select_celebahq_subset.py --hq-dir CelebAMask-HQ/CelebA-HQ-img --mapping CelebA-HQ-to-CelebA-mapping.txt \
   --identity identity_CelebA.txt --attr-file CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt \
   --gender female --attractive --out celeb_female_8k -n 8000 --copy
python generate_dataset.py --input celeb_female_8k --identity-map celeb_female_8k/identity_map.txt \
   --output dataset_female_8k_nat --gender female --attr-file CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt \
   --severity natural -k 3 --id-fraction 0.05 --save-flow --no-degrade --workers 8
```
GT 8000 × k=3 + identity 5% ≈ 2.5만 쌍, 디스크 약 10–15GB, 생성은 workers=8 기준 대략 1–3시간입니다.

## update10: 돌린 얼굴 (yaw 10~45°) — 3D 기준 왜곡 (실험 단계)

정면용 2D 왜곡을 돌린 얼굴에 그대로 쓰면 원근이 맞지 않아요 (먼 쪽 볼이 튀어나가거나, 대칭축이 화면 좌우로 잡힘).
`--pose3d`를 켜면 다음 순서로 만들어요.

1. MediaPipe 478점을 z까지 받아, 얼굴 좌우 대칭면(3D 정중선)을 찾아 yaw(도)를 계산 (`fdlib/pose3d.py: symmetry_frame`)
2. 메시를 yaw만큼 되돌려 정면(canonical)으로 만든 뒤, update9 왜곡을 **그대로** 적용 (모든 축, grouped realism clip, 티어, id-fraction 동일)
3. 정면에서 만든 변위장을 z-buffer 깊이맵을 통해 원래 각도로 되돌림 (pull-back). 다시 투영
4. 먼 쪽(카메라에서 돌아간 면)은 "정면 대비 잃은 정면성" 비율로 변위를 줄임 (far-side damping)
5. Jacobian 가드(≥0.5)는 기존과 동일

yaw≈0이면 회전=I, damping=1이라 update9와 같은 장이 나옵니다.

```
:: yaw 측정 (데이터 계획용)
python face_distort\measure_yaw.py --src dataset\gt_faces\celeb_female_8k --out test_output\yaw_report --limit 3000
:: 돌린 얼굴만 고르기 (도 단위)
python face_distort\select_celebahq_subset.py ... --yaw-deg 10 45 --out dataset\gt_faces\celeb_female_yaw
:: 생성
python face_distort\generate_dataset.py --input dataset\gt_faces\celeb_female_yaw --output dataset\dataset_female_yaw_u10 --pose3d --max-yaw-deg 45 ...
```

참고: 기존 `--max-yaw 0.30`(yaw ratio)은 약 11°, select의 0.15는 약 6°에 해당합니다.
한계: 45° 이상은 MediaPipe 랜드마크가 무너지고, 60~90° 측면은 별도 모델(3DDFA_V2 등)이 필요합니다.
주걱턱·코 높이처럼 깊이(z) 방향 변화는 아직 2D 평면 변위로만 표현됩니다.

## 알려진 한계
- 얼굴 1개짜리 정면 사진만 처리, 안경/모자/가림 필터 없음(원하면 CelebA attribute `Eyeglasses`, `Wearing_Hat` 등으로 사전 필터).
- 왜곡 σ·가중치는 손 설계 + 리얼리즘 클립입니다. 실제 인구 공분산과 완전히 같다는 보장은 없고, `estimate_ordinary_dev.py`로 Attractive=-1 통계를 넣으면 더 가까워집니다. 예전처럼 약하게 쓰려면 `--severity low` 또는 `--spec mild`.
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
| flow | 0.05 | 저장해 둔 GT flow와의 L1 (픽셀 단위). 큰 변형을 덜 억제하려고 이전 0.1에서 절반으로 낮춤 |
| TV | 0.025 | flow 공간 기울기 (부드럽게, 접힘 완화). 이전 0.05에서 절반 |
| landmark | 0.05 | `lm_y + d(lm_y)` ≈ `lm_x` (생성기 규약과 동일) |
| identity | 0.0 | `1 - cosine` (facenet-pytorch InceptionResnetV1, vggface2). 의존성이 없으면 자동으로 끔 |

### x 열화(degrade)를 어떻게 다룰지
생성기 기본값은 입력 x에 blur/JPEG/노이즈를 넣습니다. **flow만 있는 모델은 기하만 고치고 화질은 x 그대로**라서, 깨끗한 y에 대한 L1/perceptual이 "열화 제거"를 요구하게 됩니다. 성형 시뮬레이션의 목표는 기하이므로:

1. **flow 모델 학습용 데이터는 `--no-degrade`로 만드는 것을 추천합니다.** warp 규약 검사(아래)도 이 설정에서 PSNR이 가장 높습니다.
2. 이미 열화 데이터로 만들었거나, 화질 나쁜 셀카까지 보정하고 싶다면 **refine head를 켜 두세요(기본).** 기하(flow + landmark + flow L1)와 화질(refine의 L1/perceptual)이 나뉩니다. 추론에서 성형만 원하면 `infer.py --no-refine`.
3. GT 쪽의 미세 remap(`--gt-resample`)은 warp(x, GT flow)가 y와 완전히 같아지지 않게 만듭니다. flow 감독이 중요하면 생성 시 `--no-gt-resample`도 고려하세요.

### update7 (눈 크기 · 중·하안부 길이 · 비대칭)

update6 모델은 턱·코 폭은 잘 고쳤지만, 작은 눈 / 긴 중·하안부 / 코·눈 비대칭은 학습 신호가 약했습니다. update7은 그 축만 키웠고, 턱 너비·콧볼 기본 세기는 그대로입니다.

- 눈 가로·세로는 따로, 평균 면적이 약 9% 줄어들 정도로 키움 (update6은 약 4%). 가로는 20%만 확대.
- 코 길이·인중·중안부·턱 길이에 더 강한 꼬리를 두고, 리얼리즘 클립은 **축 그룹별**로 적용합니다. 눈/비대칭 필드가 콧볼 캡 때문에 짓눌리지 않습니다.
- 콧대 휨, 한쪽 콧볼, 눈 비대칭(크기·틈·높이·기울기), 눈썹 높이 비대칭, 한쪽 입꼬리, 턱 횡이동이 매 샘플에 들어갑니다.
- `infer.py --adapt`도 함께 들어 있습니다 (눈 높이·코 길이·턱 길이 단서 추가).

미리보기: `preview_natural_female.jpg`, `preview_natural_male.jpg`, `preview_update6_vs_update7.jpg`.

### update8 (거의 / 조금 / 많이 티어)

update7의 "많이 못생긴" 데이터는 그대로 두고, 그걸 **strong 티어**로 유지합니다. 축·시그마·그룹 클립은 바꾸지 않았습니다.

문제는 축이 40개 넘게 동시에 걸리면 강약이 평균으로 섞여, 얼굴 전체로 보면 다들 비슷한 "적당히 못생긴" 수준이 된다는 점이었습니다. 그래서 샘플마다 전체 세기 배율을 하나 뽑습니다.

- `almost` 33% ×U[0.12, 0.28]: 거의 안 변함. `--id-fraction`의 완전 identity(x=y)와는 다릅니다.
- `slight` 33% ×U[0.45, 0.70]: 조금 못생김.
- `strong` 33% ×U[0.97, 1.03] ≈ 1.0: update7과 동일.
- 티어 안에서 연속 흔들림이 있고, 축별 상대 세기는 예전처럼 랜덤입니다. 배율은 **클립이 끝난 필드 전체**(비대칭 포함)에 곱합니다.
- natural 기본값입니다. `--no-tiers`로 끄거나 `--tier-probs 0.3 0.4 0.3`, `--tier-scales 0.12,0.28 0.45,0.70 0.97,1.03`로 바꿀 수 있습니다.
- 콘솔에 `severity tiers: almost 33% ×U[0.12,0.28], ...`가 인쇄됩니다. 각 샘플의 `severity_tier` / `tier_scale`은 meta JSON과 manifest.csv에 들어갑니다.

512 기준 얼굴 평균 변위(같은 필드에 ×0.20 / ×0.575 / ×1.0): almost ≈ 2.5px, slight ≈ 7.3px, strong ≈ 12–14px (update7 약 14px와 일치). 랜덤 티어 전체는 p10≈2.4, 중앙값≈8.6, p90≈14.3으로 퍼집니다.

미리보기: `preview_tiers_female.jpg`, `preview_tiers_male.jpg`, `preview_tiers_example_female.jpg`, `preview_tiers_example_male.jpg` (원본 | almost | slight | strong).

### update9 (비율 + 눈·코·입 디테일)

update8의 세기 티어와 update7 축은 그대로 두고, 학습이 약했던 **얼굴 비율**과 **코·입 디테일**만 강화했습니다. 턱 너비·콧볼 등 이미 잘 되는 축은 건드리지 않았습니다.

**비율**
- 턱끝만 길어지는 축(`chin_tip_length`)과 주걱턱 축(`chin_protrusion`, 정면 2D: 턱끝 길고 볼록, 턱입술고랑 하강)을 jaw_width와 분리해 추가했습니다. 둘 다 센 꼬리가 있습니다.
- 이마 높이(`forehead_height`)는 **헤어라인이 올라가는 방향**(이마가 커짐)으로 바꿨고 세기를 키웠습니다. 헤어라인~눈썹 구간만 늘어나고, 헤어라인 위로는 바로 감쇠해서 머리카락이 번지지 않게 했습니다.
- **얼굴 폭을 길이 축과 같은 세기·꼬리로** 올렸습니다. 광대·볼·턱이 같이 넓어지고, 턱만 커지지는 않습니다.
- 샘플마다 가로/세로를 묶어 뽑습니다: 약 1/4는 폭만, 1/4는 길이만, 1/4는 둘 다, 1/4는 넓고 짧은 얼굴. 모델이 높이만 줄이고 폭을 못 잡는 어색함을 줄이기 위해서입니다.
- 이마:중안:하안 비율을 한 구간은 늘리고 다른 구간은 줄이는 `face_thirds` 축을 추가했습니다. 실제 범위 안으로 클립됩니다.

**디테일**
- 콧대 휨을 키웠습니다. 콧대·코끝의 옆이동, C커브, 콧대 축 기울기(`nose_axis_tilt`)가 들어갑니다.
- 입술선 전체 기울기, 한쪽 입꼬리 위/아래, 윗입술 비대칭, 입 횡이동을 추가/강화했습니다.
- update7의 눈 축은 유지하고, 눈 비대칭만 조금만 키웠습니다.

`infer.py --adapt`는 긴 턱끝, 높은 이마, 넓은 얼굴, 콧대 휨, 입술 기울기가 있으면 세기를 더 올립니다.

미리보기: `preview_u8_vs_u9_female.jpg`, `preview_u8_vs_u9_male.jpg` (원본 | update8 strong | update9 strong), `preview_tiers_female.jpg`, `preview_tiers_male.jpg`.



### 실행 (Windows cmd / CUDA, 권장 재학습)

업데이트 zip을 덮어쓸 때는 폴더 경로를 명령으로 입력하지 말고, `celeb-warp`에서 아래처럼 복사하세요.

```bat
xcopy /E /Y C:\Users\window\Downloads\celeb-warp_update9\face_distort face_distort\
```

```bat
cd C:\Users\window\workspace\celeb-warp
.venv\Scripts\activate

REM --- 1) 여자 셀럽 GT 8k (파일이 8k보다 적게 나오면 --max-per-identity 2 또는 --max-yaw 0.25) ---
python face_distort\select_celebahq_subset.py --hq-dir CelebAMask-HQ\CelebA-HQ-img --mapping CelebA-HQ-to-CelebA-mapping.txt --identity identity_CelebA.txt --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt --gender female --attractive --out celeb_female_8k -n 8000 --copy

REM --- 1b) 빠른 확인 (콘솔에 sigma_scale=0.3, realism-clip=2.75, severity tiers: almost 33% ... 가 보여야 함) ---
python face_distort\generate_dataset.py --input celeb_female_8k --output test_nat_u9 --gender female --severity natural -k 1 --limit 40 --save-flow --no-degrade --workers 8

REM --- 1c) 권장: 지난번처럼 GT 3000장, k=4 (약 1.26만 쌍). 이전에 k=6은 너무 오래 걸렸음.
REM     --resume 는 끊기면 manifest_partial 을 자동으로 합칩니다. 생성이 끝까지 끝나야 train/val split 이 채워집니다.
python face_distort\generate_dataset.py --input celeb_female_8k --output dataset_female_3k_u9 --gender female --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt --severity natural -k 4 --limit 3000 --id-fraction 0.05 --save-flow --no-degrade --workers 8 --resume
python face_distort\train\train.py --data dataset_female_3k_u9 --out runs\flow_female_3k_u9 --size 256 --batch 32 --epochs 40 --patience 8 --device cuda --max-disp 64 --gender female --init runs\flow_female_6k_nat\best.pt
python face_distort\train\evaluate.py --ckpt runs\flow_female_3k_u9\best.pt --data dataset_female_3k_u9 --split val --gender female --batch 16 --device cuda --out-dir eval_3k_u9
python face_distort\train\infer.py --ckpt runs\flow_female_3k_u9\best.pt --input infer_input --out-dir infer_out_u9 --strength 1.3 --adapt --device cuda

REM --- 생성을 끝까지 못 끝내고 학습하려면, split 칸을 먼저 채우세요 (같은 identity는 train/val 한쪽에만).
REM python -c "import csv,random;p=r'dataset_female_3k_u9\manifest.csv';R=list(csv.DictReader(open(p,encoding='utf-8')));I=sorted({r['identity_id'] for r in R});random.seed(0);random.shuffle(I);v=set(I[:len(I)//10]);[r.__setitem__('split','val' if r['identity_id'] in v else 'train') for r in R];w=csv.DictWriter(open(p,'w',newline='',encoding='utf-8'),fieldnames=list(R[0].keys()));w.writeheader();w.writerows(R);print(len(R),'rows',sum(r['split']=='val' for r in R),'val')"

REM --- 2) natural 데이터셋 (모든 축, sigma-scale 0.30, 2.75σ 클립, k=3, 약 2.5만 쌍) ---
REM     estimate는 이미 direction_prior_female.json이 있으면 다시 안 해도 됩니다 (클립 통계로만 쓰임).
python face_distort\generate_dataset.py --input celeb_female_8k --output dataset_female_8k_nat --identity-map celeb_female_8k\identity_map.txt --gender female --attr-file CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt --severity natural -k 3 --id-fraction 0.05 --save-flow --no-degrade --workers 8

REM --- 3) 학습 (cosine LR는 기본, val PSNR로 best.pt 저장, patience 8, 기존 2k 가중치에서 시작) ---
python face_distort\train\train.py --data dataset_female_8k_nat --out runs\flow_female_8k_nat --size 256 --batch 32 --epochs 60 --patience 8 --device cuda --max-disp 64 --gender female --init runs\flow_female_2k\best.pt

python face_distort\train\evaluate.py --ckpt runs\flow_female_8k_nat\best.pt --data dataset_female_8k_nat --split test --workers 0 --device cuda --out-dir runs\flow_female_8k_nat\eval
python face_distort\train\infer.py --ckpt runs\flow_female_8k_nat\best.pt --input my_photos --out-dir runs\flow_female_8k_nat\infer_adapt --strength 1.3 --adapt --device cuda
```

남자도 같은 순서입니다: `celeb_male_8k` → `dataset_male_8k_nat` → `runs\flow_male_8k_nat` (`--gender male`). 남자 Attractive 정면이 8k를 못 채우면 `-n 5000` 또는 `--max-per-identity 2`를 쓰세요. 이어서 학습할 가중치가 있으면 `--init runs\flow_male_2k\best.pt`.

기존 `dataset_female_2k` / `dataset_female_2k_v2`와 `runs\flow_female_2k`는 그대로 두고 **새 폴더**를 쓰세요. v2 ugly 데이터로는 학습하지 마세요.

`best.pt`는 val PSNR이 갱신될 때만 저장됩니다. `--resume`은 optimizer/step까지 복구하고, `--init`은 가중치만 불러 옵니다. `--max-disp 64`는 256 기준입니다.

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

추론 `--strength`는 flow에 곱합니다. 0은 변화 없음, 1은 학습된 크기입니다. **1.2–1.5 안에서만** 키우는 것을 권합니다. 2.0 이상으로 통째로 곱하면 작은 노이즈 변형까지 커져 얼굴이 부자연스러워집니다. 효과가 약하면 strength를 키우기보다 `--severity natural`로 GT를 늘려 재학습하세요. 일반인 얼굴이 이미 덜 매력적인 쪽에 있으면 `infer.py --adapt`가 `--strength`를 최대 `--adapt-boost`(기본 0.6, 즉 1.6배)까지 키웁니다. `--no-paste`면 정렬된 크롭만 저장하고, 기본은 원본 프레임에 다시 붙입니다.

### Windows에서 자주 막히던 점
- 설정 파일(config.yaml 한글 주석 포함)은 모두 `encoding="utf-8"`로 읽습니다. `set PYTHONUTF8=1`은 더 이상 필수는 아닙니다.
- `--amp`는 값 없이 쓸 수 있습니다(`--amp` 또는 `--amp 1`이면 켜짐, `--amp 0`이면 꺼짐). CUDA에서는 기본 auto라 빼도 AMP가 켜집니다.
- validation에서 AMP Half/Float 불일치로 landmark NME가 터지던 문제는 `sample_flow`에서 flow/grid를 float로 맞추어 고쳤습니다.
- Windows에서 DataLoader worker 기본값은 0입니다. 평가할 때도 `--workers 0`이 안전합니다. Python은 **3.12 64-bit**를 쓰세요. 3.15에는 torch/mediapipe 휠이 없습니다.
- cmd에서는 `Remove-Item`이 없습니다. venv를 지울 때는 `rmdir /s /q .venv`를 쓰세요.
- 업데이트 폴더 경로를 그대로 입력하면 "내부 또는 외부 명령이 아닙니다"가 납니다. `xcopy /E /Y ...\face_distort face_distort\`로 덮어쓰세요.
- `--attr-file CelebAMask-HQ-attribute-anno.txt`는 실패합니다. `CelebAMask-HQ\CelebAMask-HQ-attribute-anno.txt`를 쓰세요.

랜드마크 손실을 쓰는 동안에도 좌우 flip 증강은 됩니다. MediaPipe 478점의 좌우 대응은 공식 3D canonical 모델의 x-반사로 만들었습니다.

### 권장 하이퍼파라미터
- 해상도 **256**으로 시작하는 것을 권합니다. 512는 `--size 512 --max-disp 128 --batch 4~8`.
- `--max-disp` 기본은 256에서 **64** (dramatic 왜곡의 최대 변위에 여유). 클램프에 자주 걸리면 더 키우세요.
- RTX 3090 Ti: 256 / batch 32. Mac 16GB: 256 / batch 4~8 / `base_ch 32`. 메모리 부족이면 batch를 줄이거나 `--workers 0`.
- 학습률 2e-4, AdamW, **warmup + cosine annealing**(이미 기본). AMP는 CUDA에서 기본 켜짐, MPS는 기본 꺼짐(`--amp`로 시도 가능).
- 권장: `--epochs 60 --patience 8`. val PSNR이 8 에폭 동안 안 오르면 조기 종료하고, `best.pt`는 그 시점의 val 최고입니다.
- 남/여는 따로 데이터셋을 만들고 따로 학습하는 것을 권합니다. Attractive 정면 남자는 8k를 못 채울 수 있어 `--max-per-identity 2` 또는 `-n 5000`을 고려하세요.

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
- 일반인 얼굴에서의 효과가 약했던 이유는, 학습 왜곡이 실제 일반인 얼굴형과 안 겹치면 모델이 “고칠 게 없다”고 보기 때문입니다. 권장 대응은 **natural 프리셋**(모든 축을 동시에, 세기만 랜덤, 2.75σ 클립) + **GT 5k–10k** + 필요하면 `infer.py --adapt`입니다. `--strength`는 1.2–1.5를 권합니다. 2.0 이상은 얼굴이 깨지기 쉽습니다. `direction_prior_{gender}.json`이 있으면 클립이 그 ordinary 표준편차를 쓰고, 없어도 다시 estimate할 필요는 없습니다(부호는 기본 update3).
- identity loss는 기본 꺼져 있고, `facenet-pytorch`가 설치돼야 켤 수 있습니다 (`--identity 0.1`).
