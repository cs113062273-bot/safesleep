import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/objects/objects.yaml")
    ap.add_argument("--name", default="objects_v1")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = YOLO("yolov8n.pt")               # pretrained detector, fine-tuned on your classes
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=2,
        project="model",
        name=args.name,
        exist_ok=True,
    )
    metrics = model.val()   # keep default conf (0.001) here: mAP needs low-confidence boxes
    print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)

    # second pass only for a realistic confusion matrix (matches the app's threshold)
    model.val(conf=0.25, name=f"{args.name}_conf025", project="model", exist_ok=True)

if __name__ == "__main__":
    main()