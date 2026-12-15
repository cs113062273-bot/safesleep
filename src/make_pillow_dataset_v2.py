import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/raw/roboflow_pillow",
                help="unzipped Roboflow YOLOv8 export (data.yaml, train/, valid/, test/)")
ap.add_argument("--out", default="data/pillow", help="output detection dataset folder")
ap.add_argument("--pillow-names", nargs="+", default=["pillow"],
                help="keywords; any class whose name contains one of them is kept as 'pillow'")
ap.add_argument("--keep-empty", action="store_true",#activate keep empty by typing --keep-empty
                help="keep images that end up with no pillow box (as background images)")
ap.add_argument("--negatives", default=None,
                help="optional folder of images WITHOUT pillows, added as background images")
ap.add_argument("--debug", type=int, default=30, help="number of box-overlay images to save")
args = ap.parse_args()

SRC, OUT = Path(args.src), Path(args.out)
DEBUG = Path("data/pillow_det_debug")
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}  # Roboflow -> output
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
random.seed(0)

names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
if isinstance(names, dict):
    names = [names[k] for k in sorted(names)]
keywords = [k.lower() for k in args.pillow_names]
pillow_ids = {i for i, n in enumerate(names) if any(k in n.lower() for k in keywords)}

print("Classes in dataset:")
for i, n in enumerate(names):
    print(f"  {i}: {n!r} -> {'pillow (class 0)' if i in pillow_ids else 'dropped'}")
if not pillow_ids:
    raise SystemExit(f"No class name contains {keywords}. Use --pillow-names with the right word(s).")

def read_pillow_boxes(label_file):
    """Return pillow boxes as (cx, cy, w, h), normalized, from box or polygon labels."""
    boxes = []
    if not label_file.exists():
        return boxes
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            if int(float(p[0])) not in pillow_ids:
                continue
            if len(p) == 5:                                   # box: cx cy w h
                cx, cy, w, h = map(float, p[1:5])
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            else:                                             # polygon: x1 y1 x2 y2 ...
                xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        except ValueError:
            continue
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 < 0.002 or y2 - y1 < 0.002:                # skip degenerate boxes
            continue
        boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return boxes

def write_sample(img_path, boxes, split):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_path, OUT / "images" / split / img_path.name)
    text = "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in boxes)
    (OUT / "labels" / split / (img_path.stem + ".txt")).write_text(text)

stats = Counter()
debug_items = []

for rf_split, out_split in SPLITS.items():
    img_dir, lbl_dir = SRC / rf_split / "images", SRC / rf_split / "labels"
    if not img_dir.exists():
        continue
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in IMG_EXT:
            continue
        boxes = read_pillow_boxes(lbl_dir / (img_path.stem + ".txt"))
        if not boxes and not args.keep_empty:
            stats["skipped: no pillow box (use --keep-empty to keep as background)"] += 1
            continue
        write_sample(img_path, boxes, out_split)
        stats[f"kept {out_split}: {'pillow image' if boxes else 'background'}"] += 1
        stats[f"boxes {out_split}"] += len(boxes)
        if boxes:
            debug_items.append((img_path, boxes))

if args.negatives:
    neg = sorted(p for p in Path(args.negatives).iterdir() if p.suffix.lower() in IMG_EXT)
    random.shuffle(neg)
    n_val = max(1, int(len(neg) * 0.2)) if neg else 0
    for i, p in enumerate(neg):
        split = "val" if i < n_val else "train"
        write_sample(p, [], split)
        stats[f"kept {split}: background (from --negatives)"] += 1

cfg = {"train": "images/train", "val": "images/val", "names": {0: "pillow"}}
if (OUT / "images" / "test").exists():
    cfg["test"] = "images/test"
(OUT / "pillow.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

(DEBUG).mkdir(parents=True, exist_ok=True)
for img_path, boxes in random.sample(debug_items, min(args.debug, len(debug_items))):
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                      (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 255, 0), 2)
    cv2.imwrite(str(DEBUG / img_path.name), img)

print("\nSummary:")
for k, v in sorted(stats.items()):
    print(f"  {k}: {v}")
if not (OUT / "images" / "val").exists():
    print("\nWARNING: no validation images were written. Training needs a val split.")
print(f"\nDataset written to {OUT}/ (config: {OUT}/pillow.yaml)")
print(f"Check the box overlays in {DEBUG}/")