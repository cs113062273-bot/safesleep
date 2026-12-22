"""Check frame-level danger judgements on the held-out source images.

For every real image in data/posture/<split>/<class>/ we run the WHOLE pipeline on the original full image
and report how often the frame is judged DANGER (before temporal smoothing).

    python src/evaluate_pipeline.py --split test
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import SafeSleep  # noqa: E402
from posture_clip import save4  # noqa: E402
from utils import load_config  # noqa: E402


def evaluate(system, split):
    result = {}
    predictions = []
    for label in ("back", "side", "stomach"):
        counts = Counter()
        crops = sorted((Path("data/posture") / split / label).glob("*.jpg"))
        if not crops:
            raise ValueError(f"No {label} images in {split}. Run src/restore_datasets.py first.")
        for crop in crops:
            source = Path("data/raw/unsorted") / crop.name
            frame = cv2.imread(str(source))
            if frame is None:
                raise ValueError(f"Cannot read {source}. Run src/restore_datasets.py first.")
            state = system.analyse(frame)["state"].level
            counts[state] += 1
            predictions.append((split, crop.name, label, state))
        result[label] = counts
    print(f"split={split} (per-frame, no smoothing)")
    for label, counts in result.items():
        n = sum(counts.values())
        print(f"{label:8s} n={n:3d}  DANGER={counts['DANGER']:3d}  WARNING={counts['WARNING']:3d}  "
              f"OK={counts['OK']:3d}  NO_BABY={counts['NO_BABY']:3d}")
    stomach = result["stomach"]
    other = result["back"] + result["side"]
    print(f"stomach alarm recall: {stomach['DANGER']}/{sum(stomach.values())}  "
          f"false alarms on back/side: {other['DANGER']}/{sum(other.values())}")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", help="CUDA device number or cpu")
    parser.add_argument("--predictions", type=Path, help="Write the frame judgements as CSV")
    parser.add_argument("--fallback", action="store_true", help="Keep the COCO person fallback the live app uses")
    args = parser.parse_args()
    cfg = load_config()
    if args.device is not None:
        cfg["device"] = args.device
    clip_device = "cpu" if cfg["device"] == "cpu" else f"cuda:{cfg['device']}"
    # The reference run used the trained detector alone to locate the infant.
    if not args.fallback:
        cfg["models"].pop("fallback_baby_detector", None)
    cfg["models"].pop("face", None)
    with TemporaryDirectory() as temporary:
        weights = Path(temporary) / "posture_clip.joblib"
        save4(["train"], weights, device=clip_device)
        cfg["models"]["posture_clip"] = str(weights)
        predictions = evaluate(SafeSleep(cfg, fps=1), args.split)
    if args.predictions:
        with args.predictions.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("split", "file", "label", "state"))
            writer.writerows(predictions)


if __name__ == "__main__":
    main()
