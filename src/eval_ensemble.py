"""Compare YOLO-cls, CLIP-LR and their average on held-out val/test crops (CLIP fitted on TRAIN only)."""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posture_clip as pc  # noqa: E402

ALL4 = pc.ALL4
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("weights", nargs="?", default="models/posture_s/weights/best.pt")
parser.add_argument("--device", default="0", help="CUDA device number or cpu")
parser.add_argument("--predictions", type=Path, help="Write the real-image predictions as CSV")
args = parser.parse_args()
clip_device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"
yolo = YOLO(args.weights)
yolo_names = [yolo.names[i] for i in sorted(yolo.names)]
assert yolo_names == ALL4, yolo_names
clf = pc.train4(["train"], device=clip_device)
st = ALL4.index("stomach")
predictions = []
for sp in ("val", "test"):
    X, y, names = pc.gather([sp], ALL4, model_name="ViT-L/14", device=clip_device)
    real = np.array([not n.startswith("synth_") for n in names])
    paths = [str(Path("data/posture") / sp / ALL4[c] / n) for c, n in zip(y, names)]
    py = np.concatenate([np.stack([r.probs.data.cpu().numpy() for r in yolo.predict(paths[i:i + 32], imgsz=256, device=args.device, verbose=False)])
                         for i in range(0, len(paths), 32)])
    pc_ = clf.predict_proba(X)
    average = (py + pc_) / 2
    if args.predictions:
        for i in np.flatnonzero(real):
            predictions.append((sp, names[i], ALL4[y[i]], *(ALL4[p[i].argmax()] for p in (py, pc_, average))))
    for tag, P in (("YOLO-s", py), ("CLIP-L LR", pc_), ("average", average)):
        pred = P.argmax(1)
        acc = (pred[real] == y[real]).mean()
        isst = y == st
        rec = (pred[isst] == st).mean()
        fa = (pred[real & ~isst] == st).mean()
        cov = (pred[y == 1] == 1).mean()
        # alarm-style: stomach prob >= 0.30 flags danger
        rec30 = (P[isst, st] >= .3).mean(); fa30 = (P[real & ~isst, st] >= .3).mean()
        correct = int((pred[real] == y[real]).sum())
        print(f"[{sp}] {tag:10s} real-acc={acc:.3f} ({correct}/{real.sum()}) stomach recall={rec:.2f} FA={fa:.2f} | @thr0.30 recall={rec30:.2f} FA={fa30:.2f} | synth face_covered recall={cov:.2f}")

if args.predictions:
    with args.predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("split", "file", "label", "yolo", "clip", "average"))
        writer.writerows(predictions)
