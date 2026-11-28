"""SafeSleep inference pipeline: baby/object detection -> posture classification -> alarm."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm_logic import AlarmSmoother, judge_frame  # noqa: E402
from utils import ROOT, load_config  # noqa: E402

COLORS = {"OK": (80, 200, 80), "WARNING": (0, 190, 255), "DANGER": (0, 0, 255), "NO_BABY": (160, 160, 160)}


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


class SafeSleep:
    def __init__(self, cfg=None, fps=30.0):
        from ultralytics import YOLO
        self.cfg = cfg or load_config()
        m = self.cfg["models"]

        def p(s):
            return s if Path(s).is_absolute() else str(ROOT / s)

        self.objects = YOLO(p(m["objects"]))
        self.posture = YOLO(p(m["posture"]))
        self.clip = None
        if m.get("posture_clip") and Path(p(m["posture_clip"])).exists():   # optional ensemble member
            from posture_clip import ClipPosture
            device = self.cfg["device"]
            clip_device = "cpu" if device == "cpu" else f"cuda:{device}"
            self.clip = ClipPosture(p(m["posture_clip"]), device=clip_device)
        self.coco = None
        fb = m.get("fallback_baby_detector")
        if fb and Path(p(fb)).exists():
            self.coco = YOLO(p(fb))
        self.dev = self.cfg["device"]
        self.smoother = AlarmSmoother(self.cfg, fps)

    def analyse(self, frame):
        """One BGR frame -> dict(baby, probs, objects, state). No temporal smoothing."""
        th = self.cfg["thresholds"]
        half = self.dev != "cpu"
        r = self.objects.predict(frame, imgsz=self.cfg["imgsz_objects"], conf=min(th["baby_conf"], th["object_conf"]),
                                 device=self.dev, verbose=False, half=half)[0]
        baby, objs = None, []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            n = r.names[int(k)]
            if n == "baby" and c >= th["baby_conf"]:
                if baby is None or _area(b) > _area(baby):
                    baby = b
            elif n != "baby" and c >= th["object_conf"]:
                objs.append((n, float(c), b))
        if baby is None and self.coco is not None:      # fallback: COCO 'person'
            rc = self.coco.predict(frame, classes=[0], conf=th["baby_conf"], device=self.dev, verbose=False)[0]
            if len(rc.boxes):
                boxes = rc.boxes.xyxy.cpu().numpy()
                baby = boxes[int(np.argmax([_area(x) for x in boxes]))]
        probs = None
        if baby is not None:
            h, w = frame.shape[:2]
            bw, bh = baby[2] - baby[0], baby[3] - baby[1]
            x1, y1 = int(max(0, baby[0] - .1 * bw)), int(max(0, baby[1] - .1 * bh))
            x2, y2 = int(min(w, baby[2] + .1 * bw)), int(min(h, baby[3] + .1 * bh))
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                pr = self.posture.predict(crop, imgsz=self.cfg["imgsz_posture"], device=self.dev, verbose=False)[0]
                probs = {pr.names[i]: float(v) for i, v in enumerate(pr.probs.data.cpu().numpy())}
                if self.clip is not None:          # average YOLO and CLIP-LR probabilities
                    pc = self.clip.probs(crop)
                    probs = {k: (probs[k] + pc[k]) / 2 for k in probs}
        st = judge_frame(baby, probs, objs, self.cfg)
        return dict(baby=baby, probs=probs, objects=objs, state=st)

    def step(self, frame):
        """Analyse + temporal smoothing. Returns (level, reasons, info)."""
        info = self.analyse(frame)
        level, reasons = self.smoother.update(info["state"])
        return level, reasons, info

    @staticmethod
    def draw(frame, level, reasons, info):
        out = frame.copy()
        col = COLORS.get(level, (255, 255, 255))
        if info["baby"] is not None:
            x1, y1, x2, y2 = map(int, info["baby"])
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
            if info["probs"]:
                k = max(info["probs"], key=info["probs"].get)
                cv2.putText(out, f"{k} {info['probs'][k]:.0%}", (x1, max(58, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        for n, c, b in info["objects"]:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 160, 0), 2)
            cv2.putText(out, f"{n} {c:.0%}", (x1, max(54, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
        cv2.rectangle(out, (0, 0), (out.shape[1], 38), col, -1)
        txt = level + ("  " + "; ".join(reasons) if reasons and level in ("WARNING", "DANGER") else "")
        cv2.putText(out, txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out
