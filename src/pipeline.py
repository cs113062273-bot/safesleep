"""SafeSleep inference pipeline: infant/object/face detection -> posture classification -> alarm rules."""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm_logic import ALARM, DANGER, NO_BABY, OK, WARNING, SafetyMonitor, judge_frame  # noqa: E402
from utils import ROOT, load_config  # noqa: E402

COLORS = {OK: (80, 200, 80), WARNING: (0, 190, 255), DANGER: (0, 0, 255), ALARM: (0, 0, 255),
          NO_BABY: (160, 160, 160)}


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _path(s):
    return s if Path(s).is_absolute() else str(ROOT / s)


class SafeSleep:
    """Models only; one call to analyse() per frame. SafetyMonitor holds the time-window state."""

    def __init__(self, cfg=None, fps=None):
        from ultralytics import YOLO
        self.cfg = cfg or load_config()
        m = self.cfg["models"]
        self.dev = self.cfg["device"]
        self.objects = YOLO(_path(m["objects"]))
        self.posture = YOLO(_path(m["posture"]))
        self.clip = None
        if m.get("posture_clip") and Path(_path(m["posture_clip"])).exists():   # optional ensemble member
            from posture_clip import ClipPosture
            self.clip = ClipPosture(_path(m["posture_clip"]), device="cpu" if self.dev == "cpu" else f"cuda:{self.dev}")
        self.face = self._optional(YOLO, m.get("face"), "face model: the no-face rule is off")
        self.coco = self._optional(YOLO, m.get("fallback_baby_detector"), "fallback detector")

    @staticmethod
    def _optional(load, path, what):
        if not path:
            return None
        if not Path(_path(path)).exists():
            print(f"[SafeSleep] {path} not found; running without the {what}")
            return None
        return load(_path(path))

    def _boxes(self, model, frame, conf, imgsz=640, classes=None):
        r = model.predict(frame, imgsz=imgsz, conf=conf, device=self.dev, verbose=False,
                          half=self.dev != "cpu", classes=classes)[0]
        return [(r.names[int(k)].lower(), float(c), b) for b, c, k in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]

    def analyse(self, frame):
        """One BGR frame -> dict(baby, baby_source, probs, objects, faces, face_found, state). No smoothing."""
        th = self.cfg["thresholds"]
        found = self._boxes(self.objects, frame, min(th["baby_conf"], th["object_conf"]), self.cfg["imgsz_objects"])
        babies = [b for n, c, b in found if n == "baby" and c >= th["baby_conf"]]
        objs = [(n, c, b) for n, c, b in found if n != "baby" and c >= th["object_conf"]]
        source = "objects" if babies else None
        faces, face_found = [], None
        if self.face is not None:
            fd = self._boxes(self.face, frame, th["face_conf"])
            faces = [(n, c, b) for n, c, b in fd if n == "face"]
            face_found = bool(faces)
        if not babies and self.coco is not None:      # COCO 'person' crops gave better posture than the face model's
            babies = [b for _, _, b in self._boxes(self.coco, frame, th["baby_conf"], classes=[0])]
            source = "COCO person" if babies else None
        if not babies and self.face is not None:      # last resort: the face model's baby box
            babies = [b for n, _, b in fd if n == "baby"]
            source = "face model" if babies else None
        baby = max(babies, key=_area) if babies else None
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
        return dict(baby=baby, baby_source=source, probs=probs, objects=objs, faces=faces,
                    face_found=face_found, state=st)

    def monitor(self):
        """A fresh set of time-window rules (one per video stream)."""
        return SafetyMonitor(self.cfg)

    @staticmethod
    def draw(frame, level, reasons, info, banner=None):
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
        for _, c, b in info["faces"]:
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(out, (0, 0), (out.shape[1], 38), col if banner is None else (128, 128, 128), -1)
        txt = banner or (level + ("  " + "; ".join(reasons) if reasons and level in (WARNING, DANGER, ALARM) else ""))
        cv2.putText(out, txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out


def sustained(system, monitor, t, frame):
    """analyse() + time-window rules. Returns (level, reasons, info)."""
    info = system.analyse(frame)
    level, reasons = monitor.update(t, info["state"], info["face_found"])
    return level, reasons, info

