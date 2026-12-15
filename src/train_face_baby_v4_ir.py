"""face_baby_det_v4: retrain the face/baby detector on colour + IR (grayscale) images,
then compare v3 vs v4 on three validation sets.

Steps
  1. Build dataset <out>/face_v4 from data/face (data/face itself is not changed):
       train: every image twice -> original + "<name>_ir" grayscale copy (same label)
       val:   same doubling (used only for picking best.pt during training)
  2. Build three test-time val sets from data/face/images/val:
       val_color : the 10 original colour images
       val_ir    : the same 10 images in grayscale
       val_mixed : half each -> images 0,2,4,.. colour, 1,3,5,.. grayscale
  3. Train yolov8n with the same settings as face_baby_det_v3.
  4. Validate v3 and v4 on all three sets at conf=0.25 (what the app uses;
     confusion matrix) and conf=0.001 (correct mAP). Print a comparison table.

Run from the project root:
  python ..\\safesleep_claude\\train_face_baby_v4_ir.py --out ..\\safesleep_claude
"""
import argparse
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

# Filled in by main(); used by the helper functions below.
SRC = DATA = NAMES = None


def to_ir(img):
    """Colour -> grayscale, kept as 3 channels because YOLO expects 3-channel input."""
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def write_yaml(root, val_dir, train_dir="images/train"):
    cfg = {"path": str(root), "train": train_dir, "val": val_dir, "names": NAMES}
    p = root / f"{Path(val_dir).name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def add(img_path, dst_split, name, ir):
    """Copy one image (optionally as IR) and its label into DATA/<dst_split>."""
    img = cv2.imread(str(img_path))
    if img is None:
        return
    cv2.imwrite(str(DATA / "images" / dst_split / f"{name}.jpg"), to_ir(img) if ir else img)
    lbl = SRC / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
    dst = DATA / "labels" / dst_split / f"{name}.txt"
    if lbl.exists():
        shutil.copy(lbl, dst)          # boxes don't move when colour is removed
    else:
        dst.write_text("")             # no label = background image


def main():
    # Windows: everything runs inside main() so the dataloader worker processes
    # (workers=2) can re-import this file without re-running it.
    global SRC, DATA, NAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/face")
    ap.add_argument("--out", default="../safesleep_claude", help="where datasets and runs are written")
    ap.add_argument("--v3", default="runs/detect/model/face_baby_det_v3/weights/best.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--skip-train", action="store_true", help="reuse existing v4 weights, only evaluate")
    args = ap.parse_args()

    SRC = Path(args.src)
    OUT = Path(args.out).resolve()
    DATA = OUT / "face_v4"
    RUNS = OUT / "runs" / "detect"
    NAMES = yaml.safe_load((SRC / "face.yaml").read_text())["names"]


    # ---- 1 + 2. build datasets ---------------------------------------------------
    splits = ["train", "val", "val_color", "val_ir", "val_mixed"]
    for s in splits:
        for kind in ("images", "labels"):
            d = DATA / kind / s
            if d.exists():
                shutil.rmtree(d)           # rebuild from scratch each run
            d.mkdir(parents=True)

    for split in ("train", "val"):
        for p in sorted((SRC / "images" / split).iterdir()):
            add(p, split, p.stem, ir=False)
            add(p, split, p.stem + "_ir", ir=True)

    for i, p in enumerate(sorted((SRC / "images/val").iterdir())):
        add(p, "val_color", p.stem, ir=False)
        add(p, "val_ir", p.stem + "_ir", ir=True)
        add(p, "val_mixed", p.stem + ("_ir" if i % 2 else ""), ir=bool(i % 2))

    train_yaml = write_yaml(DATA, "images/val")
    test_sets = {s: write_yaml(DATA, f"images/{s}") for s in ("val_color", "val_ir", "val_mixed")}
    for s in splits:
        print(f"{s:>10}: {len(list((DATA / 'images' / s).iterdir()))} images")

    # ---- 3. train v4 (same settings as v3) ---------------------------------------
    v4_weights = RUNS / "face_baby_det_v4" / "weights" / "best.pt"
    if not args.skip_train:
        YOLO("yolov8n.pt").train(
            data=str(train_yaml), epochs=args.epochs, imgsz=640, batch=16, seed=0,
            device=0, workers=2, project=str(RUNS), name="face_baby_det_v4", exist_ok=True,
        )

    # ---- 4. evaluate both models on the three sets --------------------------------
    rows = []
    for model_name, weights in [("v3", args.v3), ("v4", v4_weights)]:
        model = YOLO(str(weights))
        for set_name, y in test_sets.items():
            # conf=0.25: confusion matrix + P/R as the app would see them
            m = model.val(data=str(y), conf=0.25, project=str(RUNS),
                          name=f"cmp_{model_name}_{set_name}", exist_ok=True, verbose=False)
            # conf=0.001 (default): mAP over the full precision-recall curve
            m_ap = model.val(data=str(y), project=str(RUNS), plots=False,
                             name=f"cmp_{model_name}_{set_name}_map", exist_ok=True, verbose=False)
            cm = m.confusion_matrix.matrix          # rows = predicted, cols = true; last = background
            rows.append((model_name, set_name, m.box.mp, m.box.mr,
                         int(cm[-1, 0]), int(cm[-1, 1]), m_ap.box.map50, m_ap.box.map))

    print("\nmodel  set         P(0.25) R(0.25) face_missed baby_missed  mAP50  mAP50-95")
    for r in rows:
        print(f"{r[0]:<6} {r[1]:<11} {r[2]:>6.2f} {r[3]:>7.2f} {r[4]:>11} {r[5]:>11} {r[6]:>6.2f} {r[7]:>9.2f}")
    print(f"\nconfusion matrices: {RUNS}/cmp_<model>_<set>/confusion_matrix.png")


if __name__ == "__main__":
    main()
