"""Run the whole pipeline on an external photo set that played no part in training or tuning.

    python src/evaluate_external.py --images data/external/images

The labels file keys each photo by SHA-256, so the photos can be renamed or kept elsewhere.
Same protocol as evaluate_pipeline.py: CLIP head fitted on the training split, trained detector
alone to find the infant, one frame per photo, no temporal smoothing.
"""
import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import SafeSleep  # noqa: E402
from posture_clip import save4  # noqa: E402
from utils import HAZARD_OBJECTS, load_config  # noqa: E402

DANGEROUS = {"stomach", "face_covered"}


def load_labels(labels, images):
    by_hash = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in sorted(images.iterdir()) if p.is_file()}
    rows = list(csv.DictReader(labels.open(encoding="utf-8")))
    missing = [r["file"] for r in rows if r["sha256"] not in by_hash]
    if missing:
        raise SystemExit(f"{len(missing)} labelled photos not found in {images}: {', '.join(missing[:5])}")
    return [(by_hash[r["sha256"]], r) for r in rows]


def evaluate(system, items):
    out = []
    for path, r in items:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot read {path}")
        info = system.analyse(frame)
        probs = info["probs"]
        pred = max(probs, key=probs.get) if probs else ""
        found = sorted({n for n, _, _ in info["objects"] if n in HAZARD_OBJECTS})
        out.append(dict(file=r["file"], label=r["posture"], ambiguous=r["ambiguous"], hazards=r["hazards"],
                        baby=int(info["baby"] is not None), posture=pred, state=info["state"].level,
                        detected=" ".join(found)))
    return out


def summary(rows, title):
    n = len(rows)
    found = [r for r in rows if r["baby"]]
    print(f"\n== {title}: {n} photos, infant found in {len(found)}/{n}")
    correct = sum(r["posture"] == r["label"] for r in found)
    print(f"posture (3 classes, among found): {correct}/{len(found)} correct")
    for label in ("back", "side", "stomach"):
        sub = [r for r in found if r["label"] == label]
        c = Counter(r["posture"] for r in sub)
        print(f"   {label:8s} n={len(sub):2d}  predicted " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    st = [r for r in rows if r["label"] == "stomach"]
    other = [r for r in rows if r["label"] != "stomach"]
    print(f"frame DANGER: stomach {sum(r['state'] == 'DANGER' for r in st)}/{len(st)}, "
          f"back/side (false alarms) {sum(r['state'] == 'DANGER' for r in other)}/{len(other)}")
    states = Counter(r["state"] for r in rows)
    print("frame states: " + "  ".join(f"{k}={v}" for k, v in sorted(states.items())))
    for cls in sorted(HAZARD_OBJECTS):
        pos = [r for r in rows if cls in r["hazards"].split()]
        neg = [r for r in rows if cls not in r["hazards"].split()]
        tp = sum(cls in r["detected"].split() for r in pos)
        fp = sum(cls in r["detected"].split() for r in neg)
        print(f"   {cls:13s} present in {len(pos):2d} photos: detected {tp:2d}; false detections in {fp}/{len(neg)} others")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, default=Path("data/external/images"))
    ap.add_argument("--labels", type=Path, default=Path("data/external/labels.csv"))
    ap.add_argument("--device", help="CUDA device number or cpu")
    ap.add_argument("--predictions", type=Path, help="Write per-photo results as CSV")
    ap.add_argument("--fallback", action="store_true", help="Keep the COCO person fallback the live app uses")
    a = ap.parse_args()
    cfg = load_config()
    if a.device is not None:
        cfg["device"] = a.device
    if not a.fallback:
        cfg["models"].pop("fallback_baby_detector", None)
    cfg["models"].pop("face", None)          # posture/object protocol; the face rule is time-based
    clip_device = "cpu" if cfg["device"] == "cpu" else f"cuda:{cfg['device']}"
    items = load_labels(a.labels, a.images)
    with TemporaryDirectory() as tmp:
        weights = Path(tmp) / "posture_clip.joblib"
        save4(["train"], weights, device=clip_device)
        cfg["models"]["posture_clip"] = str(weights)
        rows = evaluate(SafeSleep(cfg, fps=1), items)
    summary(rows, "all")
    summary([r for r in rows if r["ambiguous"] == "0"], "unambiguous posture only")
    if a.predictions:
        with a.predictions.open("w", encoding="utf-8", newline="") as s:
            w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
