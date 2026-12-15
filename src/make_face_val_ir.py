"""Make a black-and-white ("infrared-like") copy of the data/face validation set,
then validate the existing face/baby model on colour vs. IR images.

Does NOT modify data/face. Writes:
  data/face_ir/images/val, data/face_ir/labels/val, data/face_ir/face_ir.yaml
  data/face_ir/before_after.jpg       (side-by-side preview)
  runs/detect/val_face_baby_det_v3_{color,ir}_conf025/  (confusion matrices)

Run from the project root:
  python make_face_val_ir.py               # plain grayscale
  python make_face_val_ir.py --ir-effects  # + low contrast, blur, sensor noise
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/face")
ap.add_argument("--out", default="data/face_ir")
ap.add_argument("--model", default="runs/detect/model/face_baby_det_v3/weights/best.pt")
ap.add_argument("--project", default="runs/detect", help="where val results go")
ap.add_argument("--conf", type=float, default=0.25, help="threshold for the confusion matrix")
ap.add_argument("--ir-effects", action="store_true",
                help="besides grayscale, add the look of a cheap IR night camera")
args = ap.parse_args()

SRC, OUT = Path(args.src), Path(args.out)
rng = np.random.default_rng(0)  # fixed seed -> same noise every run


def to_ir(img):
    """BGR colour image -> 3-channel grayscale (YOLO expects 3 channels)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if args.ir_effects:
        # IR night images: flatter contrast, slightly soft, grainy sensor noise.
        gray = cv2.convertScaleAbs(gray, alpha=0.8, beta=20)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        noise = rng.normal(0, 8, gray.shape)
        gray = np.clip(gray + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# 1. convert images, copy labels unchanged (box positions don't move)
(OUT / "images/val").mkdir(parents=True, exist_ok=True)
(OUT / "labels/val").mkdir(parents=True, exist_ok=True)
pairs = []
for img_path in sorted((SRC / "images/val").iterdir()):
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    ir = to_ir(img)
    cv2.imwrite(str(OUT / "images/val" / img_path.name), ir)
    lbl = SRC / "labels/val" / (img_path.stem + ".txt")
    if lbl.exists():
        shutil.copy(lbl, OUT / "labels/val" / lbl.name)
    pairs.append((img, ir))
print(f"converted {len(pairs)} val images -> {OUT}/images/val")

# dataset yaml: same class names as the original
names = yaml.safe_load((SRC / "face.yaml").read_text())["names"]
cfg = {"path": str(OUT.resolve()), "train": "images/val", "val": "images/val", "names": names}
(OUT / "face_ir.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

# 2. before/after preview: each row = colour | IR, resized to the same height
rows = []
for img, ir in pairs[:4]:
    h = 300
    w = int(img.shape[1] * h / img.shape[0])
    rows.append(np.hstack([cv2.resize(img, (w, h)), cv2.resize(ir, (w, h))]))
width = max(r.shape[1] for r in rows)
rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(str(OUT / "before_after.jpg"), np.vstack(rows))
print(f"preview -> {OUT}/before_after.jpg")

# 3. validate the ORIGINAL model on colour and IR val sets at the same threshold
model = YOLO(args.model)
for tag, data in [("color", SRC / "face.yaml"), ("ir", OUT / "face_ir.yaml")]:
    m = model.val(data=str(data), conf=args.conf, project=args.project, name=f"val_face_baby_det_v3_{tag}_conf025",
                  exist_ok=True, verbose=False)
    print(f"{tag:>5}: P={m.box.mp:.2f}  R={m.box.mr:.2f}  mAP50={m.box.map50:.2f}  -> {m.save_dir}")
