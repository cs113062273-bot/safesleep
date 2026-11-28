"""Build the training sets from the reviewed pre-labels.

Posture (Model A):  data/work/posture_review.txt  -> data/posture/{train,val,test}/<class>/
    One line per sheet:  "<sheet_no> <30 chars>"  where char i labels crop (sheet_no*30+i):
      b=back  s=stomach  d=side(dside)  f=face_covered  x=skip/unusable
Objects (Model B):  data/work/boxes.json (YOLO-World pseudo-labels) + data/work/object_drop.txt
    (image names/indices rejected during review) -> data/objects/{images,labels}/{train,val,test}

Splits are grouped by source (author) so near-duplicate photos never straddle train/val/test.

    python src/build_datasets.py posture
    python src/build_datasets.py objects
"""
import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autolabel import best_baby  # noqa: E402

WORK, UNSORTED = Path("data/work"), Path("data/raw/unsorted")
CODE = {"b": "back", "s": "stomach", "d": "side", "f": "face_covered"}
OBJ_IDS = {"baby": 0, "pillow": 1, "loose_blanket": 2, "stuffed_toy": 3, "bumper": 4}
OBJ_CONF = {"baby": 0.30, "pillow": 0.30, "loose_blanket": 0.30, "stuffed_toy": 0.30, "bumper": 0.25}


def groups():
    g = {}
    with open("data/sources.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g[r["file"]] = (r["author"] or r["page"] or r["file"]).strip().lower()
    return g


def split_of(group):
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 30 else "train"


def posture():
    boxes = json.loads((WORK / "boxes.json").read_text())
    names = json.loads((WORK / "baby_images.json").read_text())
    g = groups()
    labels = {}
    for line in (WORK / "posture_review.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        no, s = line.split()
        for i, ch in enumerate(s):
            if ch in CODE:
                labels[int(no) * 30 + i] = CODE[ch]
    out = Path("data/posture")
    if out.exists():
        shutil.rmtree(out)
    cnt = Counter()
    for idx, cls in labels.items():
        name = names[idx]
        img = cv2.imread(str(UNSORTED / name))
        x1, y1, x2, y2 = map(int, best_baby(boxes[name]["dets"], boxes[name]["size"]))
        pw, ph = int((x2 - x1) * .1), int((y2 - y1) * .1)
        h, w = img.shape[:2]
        crop = img[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
        sp = split_of(g.get(name, name))
        d = out / sp / cls
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / name), crop)
        cnt[(sp, cls)] += 1
    for k, v in sorted(cnt.items()):
        print(k, v)


def objects():
    boxes = json.loads((WORK / "boxes.json").read_text())
    drop = set((WORK / "object_drop.txt").read_text().split()) if (WORK / "object_drop.txt").exists() else set()
    g = groups()
    out = Path("data/objects")
    if out.exists():
        shutil.rmtree(out)
    cnt, per = Counter(), Counter()
    for name, v in boxes.items():
        if name in drop:
            continue
        w, h = v["size"]
        dets = [d for d in v["dets"] if d["conf"] >= OBJ_CONF[d["cls"]]]
        # one baby only (largest); class-wise NMS across synonyms
        keep = []
        for d in sorted(dets, key=lambda d: -d["conf"]):
            if d["cls"] == "baby" and any(k["cls"] == "baby" for k in keep):
                continue
            if any(k["cls"] == d["cls"] and _iou(k["box"], d["box"]) > 0.5 for k in keep):
                continue
            keep.append(d)
        if not any(k["cls"] == "baby" for k in keep):
            continue
        sp = split_of(g.get(name, name))
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(UNSORTED / name, out / "images" / sp / name)
        lines = []
        for d in keep:
            x1, y1, x2, y2 = d["box"]
            x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
            lines.append(f"{OBJ_IDS[d['cls']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            per[(sp, d["cls"])] += 1
        (out / "labels" / sp / (Path(name).stem + ".txt")).write_text("\n".join(lines))
        cnt[sp] += 1
    names = "\n".join(f"  {i}: {n}" for n, i in OBJ_IDS.items())
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    print(dict(cnt))
    for k, v in sorted(per.items()):
        print(k, v)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u else 0


if __name__ == "__main__":
    {"posture": posture, "objects": objects}[sys.argv[1]]()
