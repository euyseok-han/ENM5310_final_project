# 미모 점수(SCUT-FBP5500) 평가 — celeb-warp

**평가 전용입니다. 학습 loss에 넣지 마세요** (예측기를 loss로 쓰면 그 예측기의 약점을 학습해서, 점수는 오르는데 얼굴은 이상해집니다).

추가 파일 (이 문서: `face_distort\train\README_beauty_eval.md`) (기존 파일은 하나도 안 바뀝니다):
- `face_distort\train\eval_beauty.py` — 점수 계산 + 전/후 비교 + 반복(pass) 비교
- `face_distort\train\run_recursive.py` — infer.py를 N번 반복해서 pass별 폴더를 만들어 주는 도우미

## 점수 모델
SCUT-FBP5500 논문 저자들의 ResNet-18 (점수 1~5, 사람 60명 평균). Python3용으로 다시 저장된
`Gustrd/SCUT-FBP5500-PyTorch-Model / resnet18_py3.pth` (89.5 MB, SHA-256 고정).
처음 실행할 때 자동으로 `%USERPROFILE%\.cache\celeb-warp\eval\scut_resnet18_py3.pth` 에 받습니다.
자동 다운로드가 막히면 브라우저로
https://huggingface.co/Gustrd/SCUT-FBP5500-PyTorch-Model/resolve/main/resnet18_py3.pth 를 받아 위 경로에 저장하거나
`--weights 경로` 를 주세요.

## 설치 (.venv 안에서, 새 패키지 없음)
torch, opencv, mediapipe, pillow, numpy 는 이미 프로젝트에 있습니다. 아무것도 설치하지 않아도 됩니다.
선택: 정체성 유사도(`--identity`)만 `pip install --no-deps facenet-pytorch` 가 필요합니다 (처음 쓸 때 가중치 약 100MB).

## 압축 풀기
```
cd /d C:\Users\window\workspace\celeb-warp
tar -xf celeb-warp_beauty_eval.zip
```

## (a) infer 결과 폴더 전/후 비교
infer를 `--full-res`로 돌린 폴더를 그대로 넣으면 됩니다. (`<이름>_fullres.png` = 후, 원본 = `--input`.)
```
python face_distort\train\infer.py --ckpt runs\flow_female_front_u14\best.pt --input infer_input --out-dir infer_u14_s10 --strength 1.0 --full-res --device cuda
python face_distort\train\eval_beauty.py --infer-dir infer_u14_s10 --input infer_input --out-dir beauty_u14_s10 --device auto --jitter 4 --identity
```
- `--input` 을 빼면 `*_full_before_after_fullres.png` 의 왼쪽 절반(= infer가 붙여 놓은 원본)을 before로 씁니다.
- `--full-res` 없이 돌린 폴더면 `*_pasted.png` 를 점수 냅니다 (`--which pasted|fullres|auto`). pasted는 refine head의 질감 변화가 섞여 있으니, "형태만" 평가하려면 fullres를 쓰세요.
- strength는 파일 이름에 안 남으니 strength마다 `--out-dir` 을 따로 쓰세요.

## (b) before / after 폴더를 직접 지정
파일 이름(확장자·`_fullres`/`_pasted` 제외)이 같은 것끼리 짝지어집니다.
```
python face_distort\train\eval_beauty.py --before infer_input --after infer_u14_s10 --out-dir beauty_b
```

## (c) 반복 적용 (1번 → 10번)
infer 출력 이름에는 pass 번호가 없어서 이름으로는 알 수 없습니다. 폴더를 순서대로 주세요: 원본, pass1, pass2, …
도우미가 한 번에 만들어 줍니다 (각 pass는 이전 pass의 fullres 결과를 입력으로 씀):
```
python face_distort\train\run_recursive.py --ckpt runs\flow_female_front_u14\best.pt --input infer_input --out-dir rec_u14 --passes 10 --strength 1.0 --device cuda --eval --eval-args --jitter 4 --identity
```
이미 폴더가 있으면 직접:
```
python face_distort\train\eval_beauty.py --passes infer_input rec_u14\p01 rec_u14\p02 rec_u14\p03 --out-dir beauty_rec --identity
```
출력: pass별 평균 점수, p0 대비 변화(95% CI), 직전 pass 대비 변화, 개선 비율. 평균이 올랐다가 평평해지는지, 다시 내려가는지 봅니다.

## 결과 파일
`<out-dir>\beauty_per_image.csv` (이미지별 before/after/delta/identity_sim, Excel에서 한글 파일명도 열림),
`beauty_summary.txt/json` (평균 before/after/delta, 95% CI, 개선·악화 비율).
`--save-crops` 를 주면 실제로 점수 낸 before|after 크롭을 `<out-dir>\crops` 에 저장하니, 크롭이 얼굴을 제대로 잡았는지 꼭 한 번 눈으로 확인하세요.

## 어떻게 잘라서 점수를 내나 (중요)
- 예측기가 학습한 SCUT 이미지는 얼굴이 꽉 찬 정면 350x350 크롭입니다. 그래서 기본값(`--crop face`)은 **before 이미지**의 MediaPipe 랜드마크로 SCUT와 같은 비율의 정사각형 박스(얼굴 윤곽+이마 추정 높이가 프레임의 0.70, 중심 (0.50, 0.535))를 한 번 계산하고, **같은 픽셀 박스**를 after(들)에도 그대로 적용합니다. 점수 차이가 구도 변화가 아니라 얼굴 변화만 반영하게 하려는 것입니다. 박스는 after에서 다시 찾지 않습니다.
- 그 다음은 저자 코드와 같습니다: RGB, 256x256 리사이즈, 중앙 224 크롭, ImageNet 평균/표준편차.
- `--crop full` 은 사진 전체를 같은 방식으로 처리합니다. 이미 얼굴만 꽉 찬 이미지일 때만 공정합니다 (크롭에 따라 점수가 달라집니다. 아래 주의).
- `--jitter K`: 박스를 ±3% 이동, ±5% 크기로 흔든 K개 크롭도 같이 점수 내서 평균냅니다 (before/after에 같은 흔들림). 크롭 민감도(점수 노이즈)도 같이 출력합니다.

## 읽는 법 / 주의
1. 이 점수는 "정면 무표정 얼굴을 사람들이 평균 몇 점 줄지"의 대리 지표입니다. 이 모델의 SCUT 테스트 오차는 MAE 약 0.25점이라 사진 한 장의 delta는 의미가 없고, 이미지 수십~수백 장의 평균과 95% CI로 보세요.
2. 학습 loss로 쓰면 안 되는 이유는 순환 평가가 되기 때문입니다 (같은 모델로 올리고 같은 모델로 재면 올라가는 게 당연). 지금처럼 평가에만 쓰고, 사람 선호 평가와 `--identity` 를 같이 보세요.
3. SCUT 학습 데이터는 아시아·백인 각 2000/750명 규모의 정면 얼굴이라 편향이 있고, 기하 왜곡(턱 폭 등)으로 학습한 모델이 아닙니다.
4. identity cosine 이 1.0에 가까워도 "그 사람 같다"의 충분조건은 아닙니다. 낮게 나오는 이미지를 눈으로 확인하세요.
