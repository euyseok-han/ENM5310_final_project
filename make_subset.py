import argparse, csv, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)   # 원래 데이터셋 폴더
ap.add_argument("--out", required=True)    # 새 폴더 (manifest만 생김)
ap.add_argument("-n", type=int, default=1000)  # 쓸 GT 장수
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

root = os.path.abspath(a.data)
with open(os.path.join(root, "manifest.csv")) as f:
    rows = list(csv.DictReader(f))

gts = sorted({r["gt_id"] for r in rows})
random.Random(a.seed).shuffle(gts)
keep = set(gts[:a.n])
sub = [r for r in rows if r["gt_id"] in keep]

for r in sub:  # 경로를 절대경로로 바꿔서 원본 파일을 가리키게
    for k, v in r.items():
        if k.endswith("_path") and v and not os.path.isabs(v):
            r[k] = os.path.join(root, v)

os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(sub)
print(f"{len(keep)} GT, {len(sub)} pairs -> {a.out}/manifest.csv")