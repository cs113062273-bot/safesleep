import argparse
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class MAP50Trainer(DetectionTrainer):
    """Custom trainer that saves best.pt based on mAP50 instead of default fitness."""

    def validate(self):
        previous_best = self.best_fitness
        metrics, fitness = super().validate()
        if metrics is None:
            return metrics, fitness

        fitness = metrics["metrics/mAP50(B)"]
        self.best_fitness = (
            fitness if previous_best is None else max(previous_best, fitness)
        )
        return metrics, fitness


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/objects/objects.yaml")
    ap.add_argument("--name", default="objects_v1")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = YOLO("yolov8n.pt")  # pretrained detector, fine-tuned on your classes
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=2,
        project="models",
        name=args.name,
        exist_ok=True,
        trainer=MAP50Trainer,   # pass the class itself, not MAP50Trainer()
    )

    metrics = model.val()
    print("mAP50:", metrics.box.map50, " mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
    