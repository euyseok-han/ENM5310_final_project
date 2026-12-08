import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Image directory")
args = parser.parse_args()

folder = args.input
exts = (".jpg", ".jpeg", ".png")

files = sorted(
    f for f in os.listdir(folder)
    if f.lower().endswith(exts) and os.path.isfile(os.path.join(folder, f))
)

for i, filename in enumerate(files):
    ext = os.path.splitext(filename)[1].lower()
    os.rename(
        os.path.join(folder, filename),
        os.path.join(folder, f"img{i:03d}{ext}")
    )

print(f"Renamed {len(files)} images.")