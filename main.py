"""SafeSleep live monitor.

    python main.py                       # default webcam
    python main.py --source 1            # another camera
    python main.py --source video.mp4    # video file
    python main.py --source img.jpg      # single image (saves <name>_out.jpg)
Keys: q quit.   NOT a medical device.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent / "src"))
from alarm import Alarm  # noqa: E402
from pipeline import SafeSleep  # noqa: E402
from utils import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--save", default=None, help="write annotated video to this path")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if Path(a.source).suffix.lower() in (".jpg", ".jpeg", ".png"):
        s = SafeSleep(cfg, fps=1)
        img = cv2.imread(a.source)
        info = s.analyse(img)
        out = s.draw(img, info["state"].level, info["state"].reasons, info)
        dst = str(Path(a.source).with_name(Path(a.source).stem + "_out.jpg"))
        cv2.imwrite(dst, out)
        print(info["state"].level, info["state"].reasons, info["probs"], "->", dst)
        return

    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    s, alarm, writer, t0, n = SafeSleep(cfg, fps=min(fps, 15)), Alarm(cfg["alarm"]["sound"]), None, time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        level, reasons, info = s.step(frame)
        if level == "DANGER":
            alarm.ring()
        vis = s.draw(frame, level, reasons, info)
        n += 1
        cv2.putText(vis, f"{n / (time.time() - t0):.1f} fps", (vis.shape[1] - 110, 27), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        if a.save:
            writer = writer or cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if not a.no_window:
            cv2.imshow("SafeSleep (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
