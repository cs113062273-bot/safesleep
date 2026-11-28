"""Per-class precision/recall + confusion matrix for Model A on a split of data/posture.

    python src/evaluate_posture.py --split test
"""
import argparse
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="models/posture_v1/weights/best.pt")
ap.add_argument("--data", default="data/posture")
ap.add_argument("--split", default="test")
ap.add_argument("--real-only", action="store_true", help="skip synthetic face_covered images (names start with synth_)")
a = ap.parse_args()

model = YOLO(a.weights)
names = [model.names[i] for i in sorted(model.names)]
files, truth = [], []
for ci, c in enumerate(names):
    for p in sorted((Path(a.data) / a.split / c).glob("*.jpg")):
        if a.real_only and p.name.startswith("synth_"):
            continue
        files.append(str(p))
        truth.append(ci)
pred = []
for i in range(0, len(files), 32):
    for r in model.predict(files[i:i + 32], imgsz=224, device=0, verbose=False):
        pred.append(int(r.probs.top1))
cm = np.zeros((len(names), len(names)), int)
for t, p in zip(truth, pred):
    cm[t, p] += 1
print(f"split={a.split}  n={len(files)}  accuracy={np.trace(cm) / max(1, cm.sum()):.3f}")
print("confusion (rows = truth, cols = predicted):", names)
print(cm)
for i, c in enumerate(names):
    tp, fn, fp = cm[i, i], cm[i].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
    print(f"{c:13s} n={cm[i].sum():3d}  recall={tp / max(1, tp + fn):.2f}  precision={tp / max(1, tp + fp):.2f}")
dang = [names.index(c) for c in ("stomach", "face_covered") if c in names]
if dang:
    # a dangerous image counts as caught if predicted as ANY dangerous class
    n = sum(cm[i].sum() for i in dang)
    caught = sum(cm[i, j] for i in dang for j in dang)
    print(f"dangerous-state recall (stomach or face_covered, any danger class): {caught}/{n} = {caught / max(1, n):.2f}")
