"""Train Model B (detector: baby + pillow/loose_blanket/stuffed_toy/bumper) with yolov8n."""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/objects/data.yaml")
    ap.add_argument("--name", default="objects_v1")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)        # small enough to share the GPU
    ap.add_argument("--device", default="0")
    ap.add_argument("--model", default="yolov8n.pt")
    args = ap.parse_args()

    model_dir = Path("models").resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_dir / args.model))
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=0, project=str(model_dir), name=args.name, exist_ok=True,
                patience=25, seed=42, cache=False, close_mosaic=10)
    for split in ("val", "test"):
        try:
            m = YOLO(f"models/{args.name}/weights/best.pt").val(
                data=args.data, split=split, project=str(Path("models").resolve()), name=f"{args.name}_{split}",
                exist_ok=True, device=args.device, workers=0)
            print(f"[{split}] mAP50: {m.box.map50:.3f}  mAP50-95: {m.box.map:.3f}")
            for i, c in enumerate(m.box.ap_class_index):
                print("   ", m.names[int(c)], f"P={m.box.p[i]:.2f} R={m.box.r[i]:.2f} AP50={m.box.ap50[i]:.2f}")
        except Exception as e:
            print(f"[{split}] skipped: {e}")


if __name__ == "__main__":
    main()
