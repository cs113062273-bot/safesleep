import argparse
import shutil
from collections import Counter
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/raw/roboflow_pillow",
                help="unzipped Roboflow YOLOv8 export (contains data.yaml, train/, valid/, test/)")
ap.add_argument("--out", default="data/pillow", help="output folder for the sorted images")
ap.add_argument("--pillow-names", nargs="+", default=["pillow"],
                help="keywords; any class whose name contains one of them counts as pillow")
ap.add_argument("--move", action="store_true", help="move images instead of copying them")
args = ap.parse_args()

SRC, OUT = Path(args.src), Path(args.out)
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}  # Roboflow -> output
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
if isinstance(names, dict):
    names = [names[k] for k in sorted(names)]

keywords = [k.lower() for k in args.pillow_names]
pillow_ids = {i for i, n in enumerate(names) if any(k in n.lower() for k in keywords)}

print("Classes in dataset:")
for i, n in enumerate(names):
    print(f"  {i}: {n!r} -> {'PILLOW' if i in pillow_ids else 'ignored'}")
if not pillow_ids:
    raise SystemExit(f"No class name contains {keywords}. Use --pillow-names with the right word(s).")

def has_pillow(label_file):
    """True if the label file contains at least one pillow box/polygon."""
    if not label_file.exists():
        return False
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            if int(float(parts[0])) in pillow_ids:
                return True
        except ValueError:
            continue
    return False

counts = Counter()
for rf_split, out_split in SPLITS.items():
    img_dir, lbl_dir = SRC / rf_split / "images", SRC / rf_split / "labels"
    if not img_dir.exists():
        continue
    for cls in ("pillow", "not_pillow"):
        (OUT / out_split / cls).mkdir(parents=True, exist_ok=True)

    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXT:
            continue
        cls = "pillow" if has_pillow(lbl_dir / (img.stem + ".txt")) else "not_pillow"
        dest = OUT / out_split / cls / img.name
        (shutil.move if args.move else shutil.copy2)(str(img), str(dest))
        counts[(out_split, cls)] += 1

print(f"\n{'split':<8}{'pillow':>8}{'not_pillow':>12}")
for split in ("train", "val", "test"):
    p, n = counts[(split, "pillow")], counts[(split, "not_pillow")]
    if p + n == 0:
        continue
    print(f"{split:<8}{p:>8}{n:>12}")
    if p == 0 or n == 0:
        print(f"  WARNING: '{split}' has an empty class; training needs images in both folders.")
    elif max(p, n) > 3 * min(p, n):
        print(f"  Note: '{split}' is imbalanced (more than 3:1).")

print(f"\nDone. Sorted images are in {OUT}/{{train,val,test}}/{{pillow,not_pillow}}/")