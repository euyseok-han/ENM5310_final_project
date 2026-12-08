# v8.1 변경 사항 (폭 / 폭 비대칭만. 나머지 왜곡은 v7과 동일)

## 왜 v8 zip이 과했나
`--isolate --force-strength 1.9` 미리보기는 `amt = sigma × 0.30 × 1.15 × 1.9 = 0.03146` 만 씁니다 (heavy tail / +55% 램프 / +50% 부스트 없음).
v8 생성기는 그 위에 tail×3.50, +55% 램프, +50% WIDTH_MAX_BOOST를 붙이고 Jacobian 제한까지 풀어, 최대치가 amt 0.2055까지 올라갔습니다.

측정 (광대 랜드마크 50/280, isolate와 같이 width_follow=0.60, 공개 도메인 얼굴 3장 평균, 한쪽 fw 비율):

| | amt | 광대 이동 (zygoma fw) | 1.9 미리보기 대비 |
|---|---:|---:|---:|
| 미리보기 `--force-strength 1.9` 확대 | 0.03146 | 0.0242 | 1.00× (기준) |
| **v8 zip 데이터셋 최대 확대** | **0.2055** | **0.1484** | **6.13×** |
| 미리보기 1.9 비대칭 strong (한쪽 0, 바닥 0.11) | 0.11 | 강한 쪽 0.0714 | 1.00× |
| **v8 zip 비대칭 최대 strong** | **0.2055** | **강한 쪽 0.1300** | **1.82×** |

## v8.1 캘리브레이션 (데이터셋 최대 ≈ 미리보기 1.9의 0.90배, 절대 넘지 않음)
| | amt | 광대 이동 | 1.9 대비 |
|---|---:|---:|---:|
| 데이터셋 확대/축소 상한 `WIDTH_AMT_MAX` | **0.02831** | **0.0218** | **0.90×** |
| 데이터셋 비대칭 상한 `WIDTH_ASYM_AMT_MAX` | **0.099** | 강한 쪽 **0.0643** | **0.90×** |

- `WIDTH_MAX_BOOST = 0` (v8의 +50% 제거). v7의 face_width +55% 고z 램프와 heavy tail은 그대로 두고, 꼬리만 위 상한으로 자릅니다.
- 비대칭 단계 (확률 기본 0.50 / 0.43 / 0.07)는 유지. 바닥은 (0.055, 0.099)로 낮춰 상한을 넘지 않게 했습니다.
- 대부분은 여전히 이보다 약합니다 (중앙값 ~0.02).

## 폭 말고 다른 왜곡은 v7 그대로
사용자 요청대로 **face_width / width_asym만** 바꿨습니다.

v8에서 전 필드에 영향을 주던 변경은 **되돌렸습니다**:
- `scale_field_to_jac` — v7과 바이트 단위로 동일 (protected_zone / BG_MIN_JAC 제거). 이 클램프는 합성 필드 전체에 걸리므로, 풀면 코/눈/이마 등도 v7보다 덜 줄어들었습니다.
- `invert_flow` — v7과 동일 (30회).
- `clip_field_to_real_range` — v7과 동일 (`WIDTH_CLIP_MULT` 제거. 이건 cheek_w / zygoma_prom 클립에도 영향을 줬습니다).

회귀 테스트: `face_width=0`인 무작위 파라미터 12개 + `face_width`를 끈 spec으로 sample_params 20회. **v7과 v8.1 변위 필드 최대 오차 0** (20/20 파라미터도 동일). 폭이 꺼진 샘플의 RNG 소비도 v7과 같습니다.

남긴 것 (왜곡 값 자체는 바꾸지 않음):
- 시드를 `default_rng([seed, sha256(gt_id)])`로 고정 (`--limit`/`--resume`에도 같은 이미지=같은 샘플). 파일 순서 기반이던 v7과는 다른 시퀀스가 나옵니다.
- 샘플별 로그, config.json 버전, dataset_stats.json, identity 누수 경고, jacobian 실패 시 해당 변형만 skip.
- 비대칭이 "almost" 티어에 걸리면 slight/strong에서 다시 뽑음 (폭 비대칭만).

## 미리보기
데이터셋 **실제 최대치**는 `--force-max`로 보세요. `--force-strength 1.9`는 이제 데이터셋 최대보다 약간 센 참고값입니다 (최대가 그 0.90배).

```
python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v81_width_max --force-axis width --isolate --width-sign both --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v81_asym_mild --force-axis width --isolate --width-sign + --force-width-asym --width-asym-tier mild --force-max --limit 8 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v81_asym_strong --force-axis width --isolate --width-sign + --force-width-asym --width-asym-tier strong --force-max --limit 8 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v81_asym_extreme --force-axis width --isolate --width-sign + --force-width-asym --width-asym-tier extreme --force-max --limit 8 --gender female
```

# v8.2 (이미 반영됨, 기록)

- `WIDTH_AMT_MAX = 1.15 * PREVIEW_19_AMT` = **0.03618** (v8.1의 0.90×에서 상향).
- `narrow_frac` 0.35 → **0.12** (양쪽 축소는 드물게; 여성 얼굴이 축소로 더 예뻐 보이는 문제).
- 폭 비대칭 티어/상한은 그대로 (0.50 / 0.43 / 0.07, cap 0.099).

# v8.3

## 미리보기 `--force-max`가 폭만 최대였던 점

`--isolate` 기본값은 `amt = sigma × 0.30 × 1.15 × --force-strength` (중간 세기)이라 데이터셋 최대가 아닙니다. v8.1/v8.2의 `--force-max`는 `face_width`에만 적용됐습니다. v8.3은 **모든 축**에 `--force-max`를 씁니다. 값은 `axis_sample_max()`가 `sample_params`와 같은 식(natural  Sever 상단 1.15, strength_clip 2.0, heavy tail `tail_hi`, 램프, 상한)으로 계산합니다. 실행 시 축마다 쓰는 amt를 출력합니다.

## 1. flat_jawline 상한 0.03618

요청대로 `FLAT_JAW_AMT_MAX = WIDTH_AMT_MAX` (0.03618). 캡 전에는 이론 최대가 `2.0 × 0.080 × 0.30 × 1.15 = 0.0552` 였습니다. `sample_params`와 미리보기 isolate 경로 모두 이 상한으로 자릅니다. `--force-max --force-axis flat_jawline`은 0.03618을 보여 줍니다.

## 2. morph가 기괴했던 원인과 수정

`western_pop.DEFAULT_MORPH_SCALE = 0.24` 이 설계값인데, `sample_params` / `preview_u12`가 `scale=morph_scale`(기본 1.0)을 그대로 넘기고 있었습니다. 데이터셋 morph가 설계보다 약 **4.2배** 강했습니다.

- 예: morph `face_w` 최대 0.035 × 1.8 × 1.0 = **0.06300** > `WIDTH_AMT_MAX` 0.03618.
- philtrum 0.144, eye_dist 0.1296, gonial 11.7° 등도 이름 붙은 축보다 과했습니다.

v8.3: 어디서나 유효 스케일은 `DEFAULT_MORPH_SCALE * morph_scale` 이라 `--morph-scale 1.0` = 설계값 0.24. morph `face_w`는 ±`WIDTH_AMT_MAX`로 클립(0.24 스케일에서는 최대 0.01512이라 실질적으로 여유). isolate 미리보기 occupancy는 데이터셋과 같은 **0.35** (이전 isolate는 0.55). `--force-max` morph는 모든 trait을 z=clip, 보정된 스케일로 켭니다.

0.24 적용 후 각 trait 최대는 대응되는 이름 축 최대보다 작거나 비슷합니다 (가장 가까운 것은 morph `jaw_w` 0.02290 vs `jaw_width` 0.02622). 추가 약화는 하지 않았습니다.

폭/비대칭 동작은 v8.2와 동일합니다 (`WIDTH_AMT_MAX` 0.03618, asym cap 0.099, `narrow_frac` 0.12, 티어 0.50/0.43/0.07).

```
python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_forehead --force-axis forehead --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_features --force-axis features --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_flat_jawline --force-axis flat_jawline --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_morph --force-axis morph --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_chin --force-axis chin --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_nose --force-axis nose --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_eyes --force-axis eyes --isolate --force-max --limit 12 --gender female

python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview_v83_mouth --force-axis mouth --isolate --force-max --limit 12 --gender female
```

## v8.3b (Sky t189u)
- nose_deviate capped at NOSE_DEVIATE_AMT_MAX = 0.06 (v8.3c; was ~0.1216 at dataset max, briefly 0.09).
- preview_u12 --isolate now randomizes left/right per image for all *_side keys (nose_deviate was always "left" in isolate previews; dataset sampling was already 50/50).

# v8.4 (Sky t197u/t198u)

## 버그: `--severity natural`에서 p가 무시됨 (v8.3c 이하 전부)
`sample_params(sample_all=True)`가 p>0인 모든 축을 **매 샘플에 항상 켰습니다** (실제로 p가 쓰인 건 `independent_p`인 `flat_jawline` 하나뿐). 그래서 샘플마다 55개 이름 축 중 ~54개가 동시에 켜졌고, 중안부/하관 길이·코 너비·코 휨이 늘 겹쳤습니다.

수정: sample_all에서 **모든 축**이 `rng.random() < p * p_scale` (Bernoulli)로 독립적으로 켜집니다. p=0 축은 항상 꺼짐.
- preview_u12 `--isolate` / `--force-axis`는 p와 무관하게 지정한 축을 강제로 켭니다 (그대로 동작, 테스트 추가).
- `face_width`도 p=0.55로 켜집니다 -> **폭 빈도가 달라집니다** (예전: 100% 켜짐, 이제 ~55%). 켜졌을 때의 크기 분포, cap(0.03618 / asym 0.099), narrow_frac 0.12, 비대칭 티어(0.50/0.43/0.07, 폭이 켜진 샘플 중 18%)는 그대로입니다. 전체 샘플 대비 비대칭 비율은 18% -> ~10%.
- width/length 결합(`face_aspect_mode`, wide_only 등 세로 축 감쇠)은 폭이 켜진 샘플에만 적용됩니다. 폭이 꺼진 샘플은 `face_aspect_mode="none"`, `width_follow=0`.
- 켜진 이름 축 수: 평균 54 -> 평균 ~23 (p10 19, p90 28). 샘플당 변형이 전반적으로 훨씬 듬성해집니다 (눈/입/이마 등 튜닝하지 않은 축도 p로 켜짐).

## 튜닝 (`DEFAULT_SPEC`)
| 축 | 이전 | v8.4 |
|---|---|---|
| nostril_width | p0.70 σ0.120 | p0.40 σ0.080 |
| nose_tip_width | p0.30 σ0.140 | p0.25 σ0.090 |
| nose_bridge_width | p0.32 σ0.050 | p0.25 σ0.035 |
| nose_deviate | p0.65 | p0.30 (σ, cap 0.06 그대로) |
| nose_length | p0.60 | p0.45 (σ, heavy tail 그대로) |
| midface_length | p0.55 σ0.048 heavy | p0.30 σ0.030, heavy 제거 |
| philtrum_length | p0.60 heavy | p0.35, heavy 제거 |
| chin_length | p0.45 σ0.055 heavy | p0.30 σ0.0385 (x0.7), heavy 제거 |
| chin_tip_length | p0.50 σ0.050 heavy | p0.30 σ0.035 (x0.7), heavy 제거 |
| lower_face_scale | p0.55 σ0.048 heavy | p0.30 σ0.030, heavy 제거 |
| face_length | p0.55 heavy | p0.35, heavy 제거 |
| face_thirds | p0.55 heavy | p0.35, heavy 제거 |

- `spec_for_gender("female"/"male")`가 `chin_length`를 p0.45/σ0.055 (male 0.42/0.052)로 **덮어써서** 위 튜닝을 되돌리고 있었습니다 (pipeline이 샘플마다 호출). mode만 설정하도록 수정.
- face_width / cheek_width / jaw_width / WIDTH caps / asym 티어는 건드리지 않았습니다.
- `western_pop.POP_TRAITS`에 선택적 `mult` 추가: morph `nose_w`, `midface`, `chin_len`은 0.5배 (`face_w`는 그대로). `morph_trait_maxima`도 반영.
- `DATASET_VERSION` = "v8.4".

## 미리보기: 데이터셋 랜덤 샘플 (`--with-natural`, `--force-axis` 없음)
- `generate_dataset`와 같은 호출 (`force_sign=UPDATE3_LOCKS`, realism clip 기본 2.75, 심각도 티어 almost/slight/strong). `--tier strong` 으로 최악(전체 세기) 샘플만 볼 수 있고 `--no-tiers`로 끌 수 있습니다.
- 라벨: 티어, 켜진 축 개수 n, nostril_width / nose_deviate / midface_length / chin_length / face_width 값.

```
python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview\v84_natural --with-natural --limit 16 --gender female --seed 1
python face_distort\preview_u12.py --input dataset\gt_faces\celeb_female_8k --out preview\v84_natural_strong --with-natural --tier strong --limit 16 --gender female --seed 1
```

## 테스트
`tests/test_v8_sampling.py`: 모든 축 on-rate ~= p (20000 샘플, 4.5σ 허용), p_scale, 활성 축 수 변동, 튜닝 값과 gender override 비재팽창, morph 0.5배, nose_deviate 좌우 50/50 + cap, 폭 꺼진 샘플 정리, 강제 축은 p 무시. 기존 폭 테스트는 폭이 켜진 샘플 기준으로 조정.


# v8.4y (Sky t209u/t210u): `--pose3d` 먼 쪽 얼굴 원근 보정

## 문제
`--pose3d` yaw 데이터에서 정면 기준 변형 필드를 3D로 돌려 입힐 때, 가로 이동량이 **양쪽 얼굴에 같은 픽셀만큼** 들어갔습니다 (`dx_img = dx_can * cos(yaw)`). 먼 쪽 감쇠(`visibility`)는 표면이 거의 옆으로 넘어간 부분(귀/볼 가장자리)에만 걸려서, 먼 쪽 볼·턱선은 화면에서 좁게 압축돼 있는데도 가까운 쪽과 같은 양이 움직였습니다. 그래서 먼 쪽의 **상대 변화량(이동량 / 그쪽 반쪽 얼굴 폭)** 이 가까운 쪽보다 훨씬 컸습니다 (30°에서 약 2~3배, 볼 윤곽은 최대 7배). 모델은 이걸 배워서 많이 돈 얼굴의 먼 쪽을 과하게 깎았습니다 (37번).

## 수정 (`fdlib/pose3d.py`, `fdlib/pipeline.py`)
- `far_side_factor()`: 윤곽 랜드마크 12쌍으로 행(y)마다 가까운 쪽/먼 쪽 반쪽 폭(정중선→윤곽)을 재서 `r(y) = hw_far / hw_near`를 구하고, 먼 쪽 **가로(image-x) 성분**에 `r(y) ** FAR_GAMMA`(1.25)를 곱합니다. gamma 1.0이면 먼/가까운 쪽 상대 변화가 같고, 1.25는 먼 쪽이 조금 더 약합니다 ("절대 더 크지 않게").
  - 가까운 쪽과 정중선은 factor 1 (v8.4와 동일). 정중선 근처에서 부드럽게 내려가므로 이음매가 없습니다 (가우시안 블러 + 정중선 앞쪽에서 시작하는 smoothstep 램프).
  - 세로 성분은 그대로 (기존 visibility만). 기존 visibility와는 `min`으로 합쳐서 같은 원인을 두 번 감쇠하지 않습니다.
  - 먼 쪽 윤곽이 가려지는 35°~45°에서는 먼 쪽 폭을 가까운 쪽의 8% 아래로 내리지 않습니다 (factor 하한 0.08^1.25).
  - **yaw 0에서 완전 항등**: |yaw| <= 1°에서는 factor를 적용하지 않고 (1°~6°에서 서서히 켜짐), v8.4와 비트 단위로 같습니다.
- 새 옵션 `--far-side-mode {v84,foreshorten}` (기본 `foreshorten`; generate_dataset.py, preview_u12.py). `v84` = 예전 동작. `--no-far-damp` 도 그대로 동작합니다 (preview_u12.py에도 추가).
- 코드 추가: `measure_far_side.py` (가까운/먼 쪽 변위 수치 비교), `preview_far_side.py` (전/후 이미지 + flow 크기 오버레이).
- 비대칭 width 티어 / face_asymmetry 등 좌우 축은 정면 canonical 필드에서 만들어지고 pull-back 후 먼 쪽에만 factor가 곱해지므로 그대로 동작합니다 (가까운 쪽은 v8.4와 동일).
- `DATASET_VERSION` = "v8.4y" (meta 문자열만 바뀝니다).

## 정면(비 pose3d) 데이터는 안 바뀝니다
`--pose3d`를 쓰지 않는 생성 경로는 코드가 그대로입니다. 같은 seed로 v8.4와 v8.4y에서 정면 이미지를 생성해서 gt / x / flow 파일 21개의 md5가 전부 같음을 확인했습니다. `--pose3d --far-side-mode v84`도 v8.4와 파일 51개 전부 동일합니다. 그래서 `_u12b` 정면 데이터(`dataset_female_3k_u12b`)는 그대로 재사용하면 됩니다.

## 측정 (width 축을 cap 값으로 켠 필드, 17개 얼굴 mesh를 합성 회전 + 실제 yaw 이미지)
COMBO = face+cheek+jaw width 합. 볼~턱 행에서 각 반쪽 얼굴의 바깥 절반(반폭의 0.5~1.0) 평균 바깥 이동량 / 반폭. **far/near 상대 비율** (v8.4 -> v8.4y; 1 이하면 먼 쪽이 가까운 쪽보다 상대적으로 덜 변함):

| yaw | v8.4 | v8.4y |
|---|---:|---:|
| 합성 0° | 1.03 | 1.03 (동일) |
| 합성 15° | 1.69 | 0.75 |
| 합성 30° | 2.15 | 0.31 |
| 합성 45° | 2.15 | 0.48 |
| 실제 8-22° | 1.77 | 0.74 |
| 실제 22-36° | 2.53 | 0.40 |
| 실제 36-48° | 2.58 | 0.63 |

Jacobian guard: 실제 yaw 이미지 265샘플 (k=5, seed 11) 에서 가드가 필드를 줄인 비율 5.7% -> 5.7%, jac_scale 평균 0.986 -> 0.986, 최소 face Jacobian 0.500 (가드 하한)으로 동일.

## 테스트
`tests/test_v8_sampling.py` 16개 (신규 5개): yaw 0/±0.7° 항등, 30°/45° far/near 상대 비율 <= 1 (v8.4는 > 1.4), 가까운 쪽/세로 성분 불변 + factor 부드러움, 비대칭 티어 + Jacobian guard + `--no-far-damp`, DATASET_VERSION과 CLI 기본값. `tests/data/frontal_mesh_512.npy`(랜드마크만, 얼굴 이미지 아님)를 씁니다.
