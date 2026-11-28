"""Zero-shot pre-labelling with YOLO-World, plus contact sheets for manual review.

Step 1  python src/autolabel.py detect     -> data/work/boxes.json  (candidate boxes per image)
Step 2  python src/autolabel.py sheets     -> data/work/sheets/*.jpg (numbered crops to review)

Candidate boxes are *suggestions*; a human (or reviewer) confirms them in review files
(see src/build_datasets.py). Nothing here is ground truth.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

UNSORTED = Path("data/raw/unsorted")
WORK = Path("data/work")
# prompt text -> final class name
PROMPTS = {
    "baby": "baby", "infant": "baby", "sleeping baby": "baby", "newborn": "baby",
    "pillow": "pillow", "cushion": "pillow",
    "blanket": "loose_blanket", "quilt": "loose_blanket", "bed sheet": "loose_blanket",
    "stuffed toy": "stuffed_toy", "teddy bear": "stuffed_toy", "doll": "stuffed_toy",
    "crib bumper": "bumper", "padded crib rail": "bumper",
}


def detect():
    from ultralytics import YOLOWorld
    WORK.mkdir(parents=True, exist_ok=True)
    m = YOLOWorld("models/yolov8s-worldv2.pt")
    names = list(PROMPTS)
    m.set_classes(names)
    old = WORK / "boxes.json"
    out = json.loads(old.read_text()) if old.exists() else {}   # incremental: keep existing
    files = sorted(p for p in UNSORTED.glob("*.jpg") if p.name not in out)
    for i in range(0, len(files), 16):
        batch = files[i:i + 16]
        res = m.predict([str(p) for p in batch], conf=0.12, imgsz=640, device=0, verbose=False, half=True)
        for p, r in zip(batch, res):
            h, w = r.orig_shape
            out[p.name] = [dict(cls=PROMPTS[names[int(c)]], conf=float(s), box=[float(v) for v in b])
                           for b, s, c in zip(r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist())]
            out[p.name] = dict(size=[w, h], dets=out[p.name])
        print(i, len(files), flush=True)
    (WORK / "boxes.json").write_text(json.dumps(out))


def best_baby(dets, size):
    """Largest sufficiently confident 'baby' box (x1,y1,x2,y2) or None."""
    babies = [d for d in dets if d["cls"] == "baby" and d["conf"] >= 0.2]
    if not babies:
        return None
    b = max(babies, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) * d["conf"])
    return b["box"]


def sheet(items, path, cols=6, cell=240):
    """items: list of (label_text, BGR image). Draws a numbered grid."""
    rows = (len(items) + cols - 1) // cols
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    for k, (txt, im) in enumerate(items):
        h, w = im.shape[:2]
        s = (cell - 4) / max(h, w)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))))
        r, c = divmod(k, cols)
        y, x = r * cell + 2, c * cell + 2
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.rectangle(canvas, (x, y), (x + 58, y + 22), (0, 0, 0), -1)
        cv2.putText(canvas, txt, (x + 3, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])


def sheets():
    boxes = json.loads((WORK / "boxes.json").read_text())
    outdir = WORK / "sheets"
    outdir.mkdir(exist_ok=True)
    keep = []
    for name, v in boxes.items():
        if best_baby(v["dets"], v["size"]):
            keep.append(name)
    print("images with a baby candidate:", len(keep), "of", len(boxes))
    (WORK / "baby_images.json").write_text(json.dumps(keep))
    per = 30
    for s in range(0, len(keep), per):
        items = []
        for k, name in enumerate(keep[s:s + per]):
            img = cv2.imread(str(UNSORTED / name))
            x1, y1, x2, y2 = map(int, best_baby(boxes[name]["dets"], boxes[name]["size"]))
            pw, ph = int((x2 - x1) * .1), int((y2 - y1) * .1)
            h, w = img.shape[:2]
            crop = img[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
            items.append((str(s + k), crop))
        sheet(items, outdir / f"posture_{s // per:03d}.jpg")


if __name__ == "__main__":
    {"detect": detect, "sheets": sheets}[sys.argv[1]]()
