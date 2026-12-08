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


# v8.4m: 남자 전용 모델용 남자 변형 설정 (Sky t216u–t219u)

## 원칙
- 여자 설정은 **바이트 단위로 그대로**입니다. 같은 seed로 v8.4y와 v8.4m에서 여자 데이터를 생성해서 비교했고, 정면 69개와 `--pose3d` yaw 45개 파일(gt / x / flow)의 md5가 전부 같았습니다.
- 남자도 여자와 **같은 축 전체**(코 너비/길이/코끝/콧대/휨, 콧볼, 중안부, 인중, 턱, 하안부, 얼굴 길이/삼등분, 입술, 눈 간격/기울기, 눈썹, 비대칭, morph 등)를 v8.4 Bernoulli p 게이팅으로 씁니다. far-side foreshorten(v8.4y)도 그대로입니다.
- 켜지는 축 수 (natural, 1만 샘플): 여자 평균 23.3개 (sd 3.5, 5–95% 18–29, 범위 11–36), 남자 평균 22.7개 (sd 3.5, 5–95% 17–28, 범위 10–36). p>0인 축은 여자 55개, 남자 54개입니다(측정 당시 flat_jawline이 남자에서 꺼져 있었음; 이후 p0.15로 켬).
- 남자 매력은 여러 축에서 **역U자**입니다(턱이 너무 넓어도/좁아도, 길어도/짧아도, 눈이 너무 커도/작아도 감점). GT가 셀럽(최적점 근처)이니 이런 축은 **양방향**으로 둡니다. 남자 셀럽은 이미 넓고 강한 턱 쪽 끝에 있어서, 넓히고 강하게 하는 쪽은 상한을 더 낮게 둡니다(`pos_mult`는 모든 cap을 적용한 뒤 최종값에 곱함). 눈 확대도 상한을 낮게 둡니다.

## 남자만 바뀐 축 (`fdlib/distortions.py` `MALE_SPEC_OVERRIDES`)
| 축 | 여자 (v8.4y) | 남자 (v8.4m) | 이유 |
|---|---|---|---|
| face_width | 넓힘 88 / 좁힘 12 | 넓힘 60 / 좁힘 40, 넓힘 최대 ×0.75 | 너무 넓어도(둥글고 무른 얼굴) 너무 좁아도 감점 |
| jaw_width | 50/50, 양쪽 같은 크기 | 50/50, 넓힘 최대 ×0.65 | 역U자이고, 셀럽 턱은 이미 넓은 쪽이라 더 넓히면 캐리커처가 됨 |
| chin_width | 넓힘만, p0.42 σ0.030 | 넓힘 45 / 좁힘 55, p0.40 σ0.028, 넓힘 최대 ×0.60 | 좁고 뾰족한 턱은 약해 보이고, 지나치게 넓은 턱도 감점 |
| gonial_angle | 각지게만 | 각지게 45 / 둔하게 55, 각지게 최대 ×0.60 | 무른 턱각과 과하게 각진 턱 모두 감점 |
| chin_length | 길게만 | 50/50, 길게 최대 ×0.75 | 짧은(약한) 턱과 너무 긴 턱 모두 감점 |
| chin_tip_length | 길게만 | 50/50, 길게 최대 ×0.75 | 위와 같은 이유 |
| lower_face_scale | 크게만 | 크게 60 / 작게 40, 크게 최대 ×0.70 | 무거운 하안부와 작은 하안부 모두 감점 |
| face_length | 길게만 (wide_short 커플링은 별도) | 길게 70 / 짧게 30 | 주로 긴 얼굴이 감점이지만 짧은 얼굴도 섞음 |
| chin_protrusion | p0.50 | p0.25 | 앞으로 나온 턱은 남자에게 남성적인 쪽이라, 실제 주걱턱 정도만 드물게 남김 |
| eye_width | 작게만 (lock) | 30%는 크게, 크게 최대 = 작게 최대의 0.55배 (+9.9%) | 눈이 너무 커도 감점 (Sky t218u). 확대는 조금만 |
| eye_opening | 작게만 (lock) | 25%는 크게, 최대 0.50배 (+9.7%) | 위와 같은 이유 |
| brow_eye_gap | 내림 p0.40 | 올림 p0.35 (v8.4y 남자 설정 그대로) | 눈썹이 낮고 일자인 쪽이 남성적이라 올리면 감점 |
| brow_arch | 아치를 납작하게 | 아치를 올림 (neg) | 납작한 눈썹은 남성적이라 높은 아치가 감점 |
| flat_jawline | p0.28 | p0.15 | 턱끝 짧고 뭉툭 + 각진 하관. 남자도 켜되 V라인 학습 과다를 막으려 빈도를 낮춤. 원래 턱이 각진 얼굴은 변형량이 자동으로 줄어듦 |

나머지 축(코, 중안부, 인중, 입, 눈 간격/기울기/비대칭, 이마, 볼, 이중턱, morph, width 비대칭 티어 등)은 여자와 같은 p / σ / 방향입니다.

## 코드
- `sample_params`: 축 spec에 `pos_mult` / `neg_mult`가 있으면 최종값의 그 방향 크기에 곱합니다. `lock_exempt`가 있으면 `--force-sign` / UPDATE3_LOCKS 잠금을 받지 않습니다(남자 눈 확대용). 여자와 기본 spec에는 이 키가 없어서 rng 소비와 값이 그대로입니다.
- `axis_sample_max` / `axis_force_max_amt`에도 위 내용을 반영했습니다. preview에서 `--force-max --width-sign=+`로 남자 눈 확대 쪽 최대값을 볼 수 있습니다.
- `apply_flatjaw_overrides`: `gender_locked` 축은 `--flatjaw-prob`를 무시합니다.
- `generate_dataset.py`: 남자일 때 잠금을 받지 않는 축을 로그에 출력합니다.
- 새 파일 `filter_western.py`: CelebA에는 인종 라벨이 없어서, FairFace ResNet-34(7클래스, CC BY 4.0)로 P(White) ≥ 0.5인 얼굴만 남깁니다. 가중치는 처음 실행할 때 자동으로 받습니다(85MB, sha256 확인). 결과 폴더에 `race_report.csv`를 씁니다.
- `select_celebahq_subset.py --count-only`: 속성 필터를 통과한 이미지 수와 identity 수만 출력하고 끝냅니다.
- `DATASET_VERSION` = "v8.4m".

## 테스트
`tests/test_v84m_male.py` (7개): 여자 spec과 샘플이 그대로인지, 남자 override 값, 넓힘/길게 쪽 상한이 반대쪽보다 낮은지, 눈 확대 상한, 양방향 비율, 축별 on-rate ≈ p, flat_jawline p0.15, 잠금(콧볼·eye_asym_scale) 유지, field 방향(턱 좁힘 → gonion 안쪽, 턱 짧게 → 턱끝 위쪽), Jacobian. `tests/test_v8_sampling.py`도 v8.4m 기준으로 수정했습니다.

### v8.4m 수정 (Sky t232u)
- 양방향 축(face_width, jaw_width, chin_width, gonial_angle, chin_length, chin_tip_length, lower_face_scale)의 `pos_mult` 축소를 모두 제거했습니다. 넓힘/길게 쪽 최대값이 좁힘/짧게 쪽과 같고, 여자 최대값과도 같습니다.
- chin_width의 p/σ를 여자와 같은 p0.42 σ0.030으로 되돌렸습니다.
- 눈 키우는 쪽(eye_width, eye_opening)만 기존 상한(줄이는 쪽의 0.55배, 0.50배)을 유지합니다.
- 위 표의 "max ×0.6~0.75" 항목은 더 이상 적용되지 않습니다.


# v8.4m3: 남자 전용 변형 추가 + test set 평가 스크립트 (Sky t236u)

## 원칙
- 여자 설정은 **바이트 단위로 그대로**입니다. 새 축은 `DEFAULT_SPEC`에 넣지 않고 `spec_for_gender("male")`에서만 붙기 때문에, 여자 / `--gender all` spec과 난수 흐름은 바뀌지 않습니다. 같은 seed로 v8.4m2와 v8.4m3에서 여자 데이터를 생성해 비교했고, 정면 69개와 `--pose3d` yaw 45개 파일(gt / x / flow)의 md5가 전부 같았습니다.
- 변형량은 줄이지 않았습니다. 기존 축의 p / σ / 최대값은 그대로이고, 새 축만 추가했습니다.
- `DATASET_VERSION` = "v8.4m3".

## 1. 이마가 덜 커지던 진짜 원인과 수정 (`forehead_height`, 남자만)
- 원인: 메시가 이마 중간(랜드마크 10)에서 끝나서 헤어라인은 추정값(10번 위로 glabella→10 거리의 0.5배)입니다. 기존 `_apply_forehead`는 그 추정 헤어라인 위 **0.05 fw(약 15px) 안에서 변위를 0으로** 떨어뜨렸습니다. 헤어라인을 38px 올리면 그 위 머리카락이 15px 띠에 눌려 접히고, Jacobian 가드(min 0.5)가 **필드 전체를** 줄였습니다. 최대값(0.126 fw ≈ 38px)에서 실제로 들어간 양은 약 1/3(12px)이었고, 남자 natural 샘플(메시 기준 300개)의 18%에서 이 때문에 다른 축까지 같이 줄었습니다 (jac_scale 평균 0.957). 마스크나 pad 제한은 원인이 아니었습니다(필드는 마스크 없이 이미지 전체에 적용됨).
- 수정 (남자만, `profile="shift"`): 헤어라인 위는 0.22 fw까지 **같은 양으로 통째로 올라가고**, 그 뒤 0.30 fw 가우시안으로 줄어듭니다(보통 512 크롭 밖). 머리카락은 눌리지 않고 위로 밀려 크롭 위로 나갑니다. 늘어나는 곳은 눈썹~헤어라인 이마 피부뿐입니다.
- 결과: 최대값 38px가 그대로 들어가고(가드 scale 1.0, min Jacobian 0.83~0.92), natural 샘플에서 가드가 필드를 줄인 비율이 18.3% → 0.3%로 줄었습니다. p0.82 / σ0.078 / heavy tail은 여자와 같습니다. `forehead_width`는 기존 방식 그대로입니다.
- 참고: 여자 데이터에도 같은 문제가 있습니다(바이트 동일 원칙 때문에 이번에는 안 건드림). 원하면 다음 버전에서 여자에도 켤 수 있습니다.

## 2. 새 남자 전용 축 (`MALE_EXTRA_AXES`)
| 축 | p | 크기 | 하는 일 |
|---|---|---|---|
| `jaw_rounding` | 0.35 (flat_jawline과 겹치면 빠짐, 실효 약 0.30) | σ2.0, 값 = 둥근 호까지의 비율, 최대 1.0 (중간값 ~0.6) | 턱선(gonion→턱끝)을 132/361과 턱끝에 고정한 U자 타원호 쪽으로 끌어당깁니다. 각진(육각형) 모서리는 안으로, V자/직선 구간은 밖으로 가서 "동그란 턱"이 됩니다. 원래 둥근 턱은 거의 안 움직이고, 각진 턱일수록 많이 움직입니다. 최대일 때 3~14px |
| `hairline_recede` | 0.35 | σ0.10, 최대 0.069 fw (약 20px) | M자 탈모: 관자놀이 위 헤어라인 모서리(54/103, 284/332 사이)만 위로 올리고 가운데 헤어라인은 그대로 둡니다. 머리카락은 위로 밀리기만 합니다 |
| `jowl_sag` | 0.25 | σ0.065, 최대 0.045 fw (약 13px) | 입꼬리 옆~아래 턱 몸통(150/149, 379/378 중심)과 그 아래 연부조직이 아래·바깥으로 처집니다. 턱끝과 gonion은 거의 그대로라 double_chin(턱 밑 중앙)과 다르고, 옆 턱선과 목 경계가 흐려집니다 |

충돌 처리 (`_resolve_jaw_rounding_conflicts`):
- `flat_jawline`(각진/평평)과 `jaw_rounding`(둥근)이 같이 뽑히면 서로 상쇄되므로 flat_jawline을 남기고 jaw_rounding을 뺍니다(Sky가 flat_jawline ON을 원함).
- `jaw_rounding`이 켜진 샘플에서 `gonial_angle`이 각지게(+)로 뽑혔으면 같은 크기로 둔하게(−)로 바꿉니다. 양은 줄지 않습니다.

## 3. 기존 축 남자 설정 변경
- `eye_distance`: 넓게만 → 넓게 65% / 좁게 35% (`bias_pos`, narrow_frac 0.35). 몰린 눈도 감점이라 역U자. 양쪽 최대값 같음(±0.0193 fw).
- `forehead_height`: 위 1번 (`profile="shift"`).

## 4. 이미 있어서 새로 안 만든 것 (요청 4번 검토)
- 약한/들어간 턱: 정면 2D에서는 깊이가 안 보여서 "짧은 턱 + 턱끝 올라감"으로 나타납니다. `chin_length` / `chin_tip_length` 양방향(짧게 50%)과 `flat_jawline`의 턱끝 후퇴가 이미 이걸 만듭니다. `chin_protrusion`은 반대(주걱턱) 방향만 있습니다.
- 볼/하관 살: `cheek_puff`(p0.50), `lower_face_scale`(양방향), `jaw_width` 넓힘, `double_chin`(p0.40, heavy)이 있습니다. `jowl_sag`만 추가했습니다.
- 눈썹: 남자는 낮고 일자 눈썹이 매력이라 `brow_eye_gap` 올림(p0.35)과 `brow_arch` 아치 올림이 이미 있습니다.
- 인중: 긴 인중은 남녀 모두 감점이라 `philtrum_length` 길게(p0.35)가 맞습니다. 짧은 인중은 남자에게 감점 근거가 약해서 넣지 않았습니다.
- 광대 윤곽: 광대가 뚜렷해 보이는 건 대부분 음영이라 warp로는 거의 못 바꿉니다. 윤곽 효과는 `face_width` 좁힘 + `jaw_width` 넓힘 + `cheek_puff`가 이미 만듭니다.
- 얇은/처진 입: `lips_thin`, `upper_lip_thin`, `lower_lip_thin`, `mouth_corner_droop`이 있습니다.

## 5. warp로 안 되는 것 (솔직한 한계)
- 이마/탈모: 헤어라인 위치와 모양(M자)은 옮길 수 있지만, 머리숱이 줄거나 두피가 비치는 것, 정수리 탈모는 만들 수 없습니다(새 피부/머리카락 픽셀이 필요). 헤어라인은 추정값이라, 실제 헤어라인이 추정보다 아주 낮으면 일부만 움직입니다(위쪽은 통째로 움직이도록 만들어서 추정보다 높은 쪽은 문제없음). 대머리 GT에서는 hairline_recede가 거의 안 보입니다.
- 이중턱: 턱선과 턱 밑 윤곽을 아래·바깥으로 밀어 경계를 흐리게 하는 것까지가 warp입니다. 이중턱 접힘선의 그림자, 턱 밑 음영, 턱선 그림자가 사라지는 것은 만들 수 없습니다.
- 둥근 턱: MediaPipe 턱선 랜드마크가 이미 매끈하게 정규화되어 있어서 실제 사진의 날카로운 각은 일부만 잡힙니다. 랜드마크 간격(약 25px)보다 작은 각이나 턱선 그림자는 그대로 남습니다.

## 6. flat_jawline과 남자 둥근 턱 방향에 대한 의견 (끄지 않음)
- flat_jawline은 gonion을 바깥·아래로 밀어 턱을 각지게 하고 턱끝을 올려 뭉툭하게 합니다. 모델은 그 반대(옆턱 좁히기 + 턱끝 뾰족하게 = V라인)를 배우므로, 남자에서는 "각진 턱이 매력"이라는 방향과 일부 충돌합니다. 턱끝 후퇴/뭉툭 부분은 남자에게도 맞는 방향입니다.
- 이미 p0.15로 낮고, GT 턱이 원래 각지면 양이 자동으로 줄어듭니다. 이번에는 jaw_rounding과 같이 안 뽑히게만 했습니다.
- 제안(미적용): 남자용 flat_jawline에서 gonion 바깥·아래 성분은 빼고 턱끝 후퇴·뭉툭 성분만 남기는 옵션.

## 7. test set 평가 `train/eval_testset.py`
- split은 generate_dataset.py가 manifest.csv에 **identity 단위로** train/val/test(기본 0.8/0.1/0.1, `--seed`)를 씁니다. `--id-fraction`은 split이 아니라 x≈y identity pair 비율입니다. train.py는 train으로 학습하고 val로 best.pt를 고르므로, 한 번도 안 쓴 건 test뿐입니다. 이 스크립트는 학습과 같은 `collect_rows(leak_fix=True)`로 test를 읽습니다.
- 지표: flow EPE(전체 / 변형된 영역만), landmark NME, PSNR, SSIM, L1, LPIPS(설치돼 있으면). 전부 "아무것도 안 한 입력(identity baseline)"과 나란히 보여 주고, d_psnr / d_epe / win(베이스라인보다 PSNR이 좋은 비율)도 출력합니다.
- `--strength 1.0 1.15 1.3 1.5` sweep, 체크포인트 여러 개 비교(`--ckpt a b --name m1 m2`), kind(distort/identity), pose(frontal/yaw), tier별 표, GT | 변형 | 출력 그리드(`grids/`), `summary.txt` / `summary.json` / `per_sample.csv`.
- leak 체크: 체크포인트에 저장된 학습 데이터 경로(또는 `--train-data`)의 train split에 test identity가 있는지 확인합니다.
- 주의: test set은 학습과 같은 변형 분포라 거의 항상 잘 나옵니다. 실제 사진에서 1.3이 필요했던 것처럼, test set의 최적 strength는 실제 사진보다 낮게 나오는 게 정상입니다.

## 테스트
- `tests/test_v84m3_male.py` (9개, 신규): 여자/all에 새 키 없음, 남자 spec 값·멱등성, on-rate(jaw_rounding ≈ 0.35×0.85, hairline 0.35, jowl 0.25, eye_distance 좁게 비율 ≈ 0.35), jaw_rounding과 flat_jawline 비공존·gonial 부호, 이마 shift가 머리카락을 통째로 올리고 가드에 안 걸림(기존 band는 절반 이상 깎임), M자 모양, jaw_rounding이 호 쪽으로 가고 각진 턱은 안쪽으로, jowl 방향, 새 축 전부 최대로 동시에 줘도 접힘 없음, natural 샘플 realism/Jacobian.
- `tests/test_v84m_male.py`, `tests/test_v8_sampling.py`: v8.4m3 기준으로 수정, 전부 통과.


# v8.4m3b: preview_u12 `--all-axes` / `--direction default|reverse` (Sky t239u)

- 바뀐 파일은 `preview_u12.py`, 새 테스트 `tests/test_v84m3b_preview_direction.py`, 이 CHANGELOG뿐입니다. `fdlib/distortions.py`(Sky가 로컬에서 고친 MALE_SPEC_OVERRIDES 포함)와 `sample_params`는 건드리지 않았습니다. 여자 데이터 생성 결과(정면 69개, yaw 45개 파일)는 v8.4m3와 md5가 같습니다.
- `--all-axes`: 그 성별 spec에서 p > 0인 모든 축(+ 데이터셋이 쓰는 region_morph)을 한 번에 겁니다. `--force-max`를 자동으로 켭니다. `--exclude-axis <축>`으로 특정 축을 뺄 수 있습니다.
- `--direction default`: 모든 축을 **기본(못생김/주 방향) 최대**로 둡니다.
  - pos / bias_pos / bimodal / signed → hi, neg → lo, face_width → 넓어지는 쪽 최대(fw_hi).
  - 기존 문제 수정: 남자 눈(`eye_width` / `eye_opening`, lock_exempt)은 예전 `--force-max`의 `+`가 *커지는* 쪽을 골랐습니다. `--direction default`에서는 **작아지는 쪽(lo)**이고, `reverse`는 reverse_scale이 적용된 커지는 쪽 최대입니다.
- `--direction reverse`: `axis_sample_max`가 알려 주는 반대쪽 끝점입니다. 눈이 커지는 쪽(reverse_frac × reverse_scale), bias_pos의 좁아지는 쪽, signed / bimodal의 반대 방향입니다. 데이터셋에 반대쪽이 없는 축(한 방향 축, UPDATE3_LOCKS로 잠긴 축, flat_jawline / nose_deviate / jaw_rounding)은 0입니다. region_morph는 모든 trait의 부호를 뒤집습니다.
- `--direction`은 `--force-max`(또는 `--all-axes`)와 같이만 씁니다. 기존 `--force-axis` / `--width-sign` 동작은 그대로입니다(기존 커맨드의 프리뷰 이미지 md5 동일, stats json에는 새 옵션 값 3개만 추가됨).
- 데이터셋 샘플러와 같은 충돌 규칙을 그대로 적용합니다.
  - flat_jawline이 켜져 있으면 jaw_rounding을 뺍니다. 그래서 default 전체 max에는 jaw_rounding이 없습니다. 보려면 `--exclude-axis flat_jawline`을 붙이세요. 그러면 gonial_angle(+)이 둔한 쪽으로 뒤집힙니다.
  - flat_jawline이 켜져 있으면 jaw_width ×0.45, gonial ×0.35, chin_width ×0.40, chin_length / chin_tip / chin_protrusion ×0.35로 줄어듭니다.
  - face_width × face_length(wh_couple)는 데이터셋에서 4가지 모드를 무작위로 고릅니다. 이 프리뷰는 아무것도 줄이지 않는 "both"를 씁니다. 단, 여자가 reverse일 때는 face_length가 음수인데, 이건 데이터셋에서 wide_short로만 생기므로 wide_short(face_thirds / lower_face_scale / midface ×0.25)를 씁니다.
  - 좌우 side 키와 face_thirds의 long/short는 이미지마다 무작위로 고릅니다.
- 출력:
  - 시작 시 축별 표(mode, 데이터셋 lo/hi, 요청값, 상호작용 규칙 뒤 실제값, 이유)를 찍습니다.
  - 이미지마다 fold-guard(Jacobian) 축소율과 realism scale을 찍고, 마지막에 요약을 냅니다.
  - 이미지 라벨: `ALL default n=57 guard=0.46 J=0.50`.
- 참고: 모든 축을 동시에 최대로 걸면 접힘 방지 장치가 **필드 전체를** 줄입니다. 남자 default 평균 0.46, reverse 평균 0.60, yaw default 0.46, 여자 default 0.34, 여자 reverse 0.67이었습니다. 파라미터는 각 축의 데이터셋 최대값이지만, 화면에 보이는 양은 그 guard 배율만큼 줄어듭니다.
