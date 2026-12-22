import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/raw/roboflow_face")
ap.add_argument("--out", default="data/face")
ap.add_argument("--scale", type=float, default=2.0,
                help="face side = scale * max(width, height) of the eye box (+ nose box if present)")
ap.add_argument("--keep-negatives", action="store_true",
                help="keep images with no eye/nose labels as 'no face' images")
ap.add_argument("--keep-baby", action="store_true",
                help="also write the baby box as class 1")
ap.add_argument("--debug", type=int, default=40, help="number of overlay images to save")
args = ap.parse_args()
#we use --keep-negatives and --keep-face
SRC, OUT = Path(args.src), Path(args.out)
DEBUG = Path("data/face_debug")
random.seed(0)

names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
if isinstance(names, dict):
    names = [names[k] for k in sorted(names)]

def kind_of(name):
    n = name.lower().replace("_", " ").replace("-", " ")
    if "eye" in n:          # 'open eye' and 'close eye' both count as the eye box
        return "eye"
    if "nose" in n:
        return "nose"
    if "baby" in n:
        return "baby"
    return None

kinds = {i: kind_of(n) for i, n in enumerate(names)}
print("Class mapping (check this!):")
for i, n in enumerate(names):
    print(f"  {i}: {n!r} -> {kinds[i]}")

def read_boxes(label_file):
    """Returns (class_id, x1, y1, x2, y2) with normalized coordinates."""
    out = []
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cid = int(p[0])
        if len(p) == 5:                                   # box: cx cy w h
            cx, cy, w, h = map(float, p[1:5])
            out.append((cid, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        else:                                             # polygon labels
            xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
            out.append((cid, min(xs), min(ys), max(xs), max(ys)))
    return out

def derive_face(parts, w, h, scale):
    """Square box (in pixels) centered on the eye box (+ nose box), returned normalized."""
    x1, y1 = min(b[0] for b in parts) * w, min(b[1] for b in parts) * h
    x2, y2 = max(b[2] for b in parts) * w, max(b[3] for b in parts) * h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = scale * max(x2 - x1, y2 - y1) / 2
    return (max(0, cx - half) / w, max(0, cy - half) / h,
            min(w, cx + half) / w, min(h, cy + half) / h)

def yolo_line(cls, b):
    return f"{cls} {(b[0]+b[2])/2:.6f} {(b[1]+b[3])/2:.6f} {b[2]-b[0]:.6f} {b[3]-b[1]:.6f}"

def draw(path, face, parts, dest):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    for b in parts:
        cv2.rectangle(img, (int(b[0]*w), int(b[1]*h)), (int(b[2]*w), int(b[3]*h)), (255, 0, 0), 1)
    cv2.rectangle(img, (int(face[0]*w), int(face[1]*h)), (int(face[2]*w), int(face[3]*h)), (0, 255, 0), 2)
    cv2.imwrite(str(dest), img)

stats = Counter()
debug_face, debug_none = [], []

for rf_split, out_split in {"train": "train", "valid": "val", "test": "test"}.items():
    img_dir, lbl_dir = SRC / rf_split / "images", SRC / rf_split / "labels"
    if not img_dir.exists():
        continue
    (OUT / "images" / out_split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / out_split).mkdir(parents=True, exist_ok=True)

    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = lbl_dir / (img_path.stem + ".txt")
        parts = {"eye": [], "nose": [], "baby": []}
        for cid, *box in (read_boxes(lbl) if lbl.exists() else []):
            if kinds.get(cid):
                parts[kinds[cid]].append(tuple(box))

        if len(parts["baby"]) > 1:
            stats["skipped: several babies in image"] += 1
            continue
        # One eye box (covering both eyes) and at most one nose box are expected per face.
        if len(parts["eye"]) > 1 or len(parts["nose"]) > 1:
            stats["skipped: several eye/nose boxes (ambiguous)"] += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            stats["skipped: unreadable image"] += 1
            continue
        h, w = img.shape[:2]

        lines = []
        if len(parts["eye"]) == 1:                        # eye box found -> derive the face box
            landmarks = parts["eye"] + parts["nose"]      # nose box is added when present
            face = derive_face(landmarks, w, h, args.scale)
            lines.append(yolo_line(0, face))
            debug_face.append((img_path, face, landmarks))
            status = "face"
        elif not parts["eye"] and not parts["nose"]:      # nothing labeled
            debug_none.append(img_path)
            if not args.keep_negatives:
                stats["skipped: no eye/nose labels (see --keep-negatives)"] += 1
                continue
            status = "no face"
        else:                                             # nose only, no eye box
            stats["skipped: nose labeled but no eye box"] += 1
            continue

        if args.keep_baby and parts["baby"]:
            lines.append(yolo_line(1, parts["baby"][0]))

        shutil.copy2(img_path, OUT / "images" / out_split / img_path.name)
        (OUT / "labels" / out_split / (img_path.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""))
        stats[f"kept {out_split}: {status}"] += 1

cfg = {"train": "images/train", "val": "images/val",
       "names": {0: "face", 1: "baby"} if args.keep_baby else {0: "face"}}
if (OUT / "images" / "test").exists():
    cfg["test"] = "images/test"
(OUT / "face.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

(DEBUG / "face").mkdir(parents=True, exist_ok=True)
(DEBUG / "no_labels").mkdir(parents=True, exist_ok=True)
for path, face, landmarks in random.sample(debug_face, min(args.debug, len(debug_face))):
    draw(path, face, landmarks, DEBUG / "face" / path.name)
for path in random.sample(debug_none, min(30, len(debug_none))):
    shutil.copy2(path, DEBUG / "no_labels" / path.name)

print("\nSummary:")
for k, v in sorted(stats.items()):
    print(f"  {k}: {v}")
print(f"\nDataset written to {OUT}/ (config: {OUT}/face.yaml)")
print(f"Check the overlays in {DEBUG}/face/ (green = generated face box, blue = eye/nose boxes)")