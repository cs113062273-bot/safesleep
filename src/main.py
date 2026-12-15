import argparse
import threading
import time

import cv2
from ultralytics import YOLO

from alarm_logic import ALARM, OK, WARNING, Rules, SafetyMonitor

FONT = cv2.FONT_HERSHEY_SIMPLEX
LEVEL_COLOR = {OK: (0, 150, 0), WARNING: (0, 160, 255), ALARM: (0, 0, 255)}  # BGR


class Beeper:
    """Beeps in a background thread while the alarm is active (Windows; falls back to the terminal bell)."""

    def __init__(self):
        self.active = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            if self.active.is_set():
                try:
                    import winsound
                    winsound.Beep(1000, 300)
                except Exception:
                    print("\a", end="", flush=True)
                time.sleep(0.7)
            else:
                time.sleep(0.1)


def detections(result, min_conf):
    """Boxes above min_conf as (class_name, confidence, (x1, y1, x2, y2))."""
    out = []
    for box in result.boxes:
        conf = float(box.conf[0])
        if conf >= min_conf:
            name = result.names[int(box.cls[0])].lower()#box.cls is a array only holding one value(class id) result.names ,atch it to the class name 
            out.append((name, conf, tuple(box.xyxy[0].tolist())))
    return out


def classify_posture(model, image, min_conf):
    """Returns ('dangerous' | 'warning' | 'safe' | None, confidence)."""
    r = model(image, verbose=False)[0]
    conf = float(r.probs.top1conf)
    name = r.names[int(r.probs.top1)].lower()
    if name.startswith("danger"):
        name = "dangerous"
    return (name if conf >= min_conf else None), conf


def crop(frame, box, pad=0.1):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return frame[max(0, int(y1 - ph)):min(h, int(y2 + ph)), max(0, int(x1 - pw)):min(w, int(x2 + pw))]


def draw(frame, items, color):
    for name, conf, (x1, y1, x2, y2) in items:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (int(x1), max(15, int(y1) - 5)), FONT, 0.5, color, 1)


def stamp(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index (e.g. 0) or path to a video file")#the camera of the laptop 
    ap.add_argument("--face-model", default="runs/detect/model/face_baby_det_v5/weights/best.pt")  # v5: colour + IR + dark/blurry IR
    ap.add_argument("--pillow-model", default="runs/detect/model/pillow/weights/best.pt")
    ap.add_argument("--posture-model", default="runs/classify/model/posture_test_model/weights/best.pt")
    ap.add_argument("--face-conf", type=float, default=0.25)
    ap.add_argument("--pillow-conf", type=float, default=0.30)
    ap.add_argument("--posture-conf", type=float, default=0.60)#if all possibilities is lower than the threshol then output none
    ap.add_argument("--hold", type=float, default=5.0, help="seconds before face/posture rules fire")
    ap.add_argument("--pillow-hold", type=float, default=1.0, help="seconds a pillow must be seen (0 = immediately)")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--save", default=None, help="write the annotated video to this path (.mp4)")#if want type the path
    ap.add_argument("--no-show", action="store_true", help="do not open a window")#type --no-show to show
    ap.add_argument("--no-sound", action="store_true")
    args = ap.parse_args()

    face_model = YOLO(args.face_model)
    pillow_model = YOLO(args.pillow_model)
    posture_model = YOLO(args.posture_model)
    monitor = SafetyMonitor(Rules(face_missing_s=args.hold, danger_posture_s=args.hold,
                                  warning_posture_s=args.hold, pillow_s=args.pillow_hold))
    beeper = None if args.no_sound else Beeper()

    is_file = not args.source.isdigit()
    cap = cv2.VideoCapture(args.source if is_file else int(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    start = time.monotonic()
    frame_idx, last_level = -1, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.stride:
            continue
        # Video files use video time (works at any processing speed); a camera uses the wall clock.
        t = frame_idx / fps if is_file else time.monotonic() - start

        found = detections(face_model(frame, verbose=False)[0], args.face_conf)# output two arrays for two detection of one image
        faces = [d for d in found if d[0] == "face"]
        babies = [d for d in found if d[0] == "baby"]
        pillows = detections(pillow_model(frame, verbose=False)[0], args.pillow_conf)

        # Posture model input: the baby crop if the face model also finds 'baby', else the full frame.
        posture_img = crop(frame, max(babies, key=lambda d: d[1])[2]) if babies else frame
        posture, _ = classify_posture(posture_model, posture_img, args.posture_conf) if posture_img.size else (None, 0)

        level, reasons = monitor.update(t, bool(faces), posture, bool(pillows))

        if level != last_level:
            print(f"[{stamp(t)}] {level}" + (": " + "; ".join(reasons) if reasons else ""))
            last_level = level
        if beeper:
            (beeper.active.set if level == ALARM else beeper.active.clear)()

        draw(frame, faces, (0, 255, 0))
        draw(frame, pillows, (0, 165, 255))
        draw(frame, babies, (255, 160, 0))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), LEVEL_COLOR[level], -1)
        text = f"{level} | posture: {posture or '-'}" + (" | " + "; ".join(reasons) if reasons else "")
        cv2.putText(frame, text, (10, 27), FONT, 0.65, (255, 255, 255), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps / args.stride, (w, h))
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("SafeSleep", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()