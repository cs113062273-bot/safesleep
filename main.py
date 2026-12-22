"""SafeSleep live monitor.

    python main.py                                  # webcam 0
    python main.py --source 1                       # another camera
    python main.py --source video.mp4 --save out.mp4
    python main.py --source photo.jpg               # one photo (saves <name>_out.jpg)
Press q to quit.   NOT a medical device.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent / "src"))
from alarm import Beeper  # noqa: E402
from alarm_logic import ALARM  # noqa: E402
from pipeline import SafeSleep, sustained  # noqa: E402
from utils import load_config  # noqa: E402


def stamp(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera index, video file or photo")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (raise it on a slow PC)")
    ap.add_argument("--save", default=None, help="write the annotated video to this path (.mp4)")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--no-sound", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    system = SafeSleep(cfg)

    if Path(a.source).suffix.lower() in (".jpg", ".jpeg", ".png"):
        img = cv2.imread(a.source)
        if img is None:
            raise SystemExit(f"Cannot read {a.source}")
        info = system.analyse(img)
        out = system.draw(img, info["state"].level, info["state"].reasons, info)
        dst = str(Path(a.source).with_name(Path(a.source).stem + "_out.jpg"))
        cv2.imwrite(dst, out)
        print(info["state"].level, info["state"].reasons, info["probs"], "->", dst)
        return

    is_file = not a.source.isdigit()
    cap = cv2.VideoCapture(a.source if is_file else int(a.source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {a.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    monitor = system.monitor()
    beeper = Beeper() if cfg["alarm"]["sound"] and not a.no_sound else None
    writer, start, frame_idx, last_level = None, time.monotonic(), -1, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % a.stride:
            continue
        # Video files use video time (same result at any processing speed); a camera uses the wall clock.
        t = frame_idx / fps if is_file else time.monotonic() - start
        tic = time.monotonic()
        level, reasons, info = sustained(system, monitor, t, frame)
        if level != last_level:
            print(f"[{stamp(t)}] {level}" + (": " + "; ".join(reasons) if reasons else ""))
            last_level = level
        if beeper:
            beeper.set(level == ALARM)
        vis = system.draw(frame, level, reasons, info)
        cv2.putText(vis, f"{1 / max(1e-3, time.monotonic() - tic):.1f} fps", (vis.shape[1] - 110, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        if a.save:
            writer = writer or cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride,
                                               (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if not a.no_show:
            cv2.imshow("SafeSleep (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
