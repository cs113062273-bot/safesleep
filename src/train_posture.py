"""Train Model A (posture classifier, yolov8n-cls) on data/posture/{train,val,test}/<class>/*.jpg"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/posture")
    ap.add_argument("--name", default="posture_v1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)       # small enough to share the GPU
    ap.add_argument("--device", default="0")
    ap.add_argument("--model", default="yolov8n-cls.pt")
    args = ap.parse_args()

    model_dir = Path("models").resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_dir / args.model))
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=0, project=str(model_dir), name=args.name, exist_ok=True,
        patience=20, seed=42, dropout=0.2,
        # augmentation suited to a crib camera: flips/rotations/lighting
        fliplr=0.5, degrees=15, hsv_v=0.5, scale=0.3, erasing=0.2,
    )
    for split in ("val", "test"):
        try:
            m = YOLO(f"models/{args.name}/weights/best.pt").val(
                data=args.data, split=split, project=str(Path("models").resolve()), name=f"{args.name}_{split}",
                exist_ok=True, device=args.device, workers=0)
            print(f"[{split}] top1 accuracy:", m.top1)
        except Exception as e:
            print(f"[{split}] skipped: {e}")


if __name__ == "__main__":
    main()
