"""Turn per-frame observations into a stable alarm state (temporal smoothing)."""
from collections import deque
from dataclasses import dataclass, field

from utils import HAZARD_OBJECTS, near

OK, WARNING, DANGER, NO_BABY = "OK", "WARNING", "DANGER", "NO_BABY"


@dataclass
class FrameState:
    level: str = OK
    reasons: list = field(default_factory=list)


def judge_frame(baby_box, posture_probs, objects, cfg):
    """Instantaneous judgement for ONE frame (no smoothing).

    posture_probs: {class: prob} or None;  objects: [(class, conf, box)]
    """
    th = cfg["thresholds"]
    if baby_box is None:
        return FrameState(NO_BABY, ["baby not found"])
    reasons, level = [], OK
    if posture_probs:
        if posture_probs.get("stomach", 0) >= th["stomach_prob"]:
            reasons.append(f"stomach sleeping ({posture_probs['stomach']:.0%})")
            level = DANGER
        if posture_probs.get("face_covered", 0) >= th["face_covered_prob"]:
            reasons.append(f"face covered ({posture_probs['face_covered']:.0%})")
            level = DANGER
        if level == OK and cfg["alarm"]["side_is_warning"] and posture_probs.get("side", 0) >= 0.5:
            reasons.append("side sleeping")
            level = WARNING
    for cls, conf, box in objects:
        if cls in HAZARD_OBJECTS and near(box, baby_box, th["object_near_baby_margin"]):
            reasons.append(f"{cls} near baby")
            if level == OK:
                level = WARNING
    return FrameState(level, reasons)


class AlarmSmoother:
    """Fires only if danger persists: >= danger_ratio of frames within window_seconds."""

    def __init__(self, cfg, fps=30.0):
        a = cfg["alarm"]
        self.n = max(3, int(a["window_seconds"] * fps))
        self.hi, self.lo = a["danger_ratio"], a["clear_ratio"]
        self.hist = deque(maxlen=self.n)
        self.active = False
        self.last = FrameState()

    def update(self, st: FrameState):
        self.last = st
        self.hist.append(st.level)
        if len(self.hist) < self.n // 2:          # not enough evidence yet
            return OK, st.reasons
        ratio = sum(l == DANGER for l in self.hist) / len(self.hist)
        warn = sum(l in (WARNING, DANGER) for l in self.hist) / len(self.hist)
        if not self.active and ratio >= self.hi:
            self.active = True
        elif self.active and ratio < self.lo:
            self.active = False
        if self.active:
            return DANGER, st.reasons
        if warn >= self.hi:
            return WARNING, st.reasons
        return (NO_BABY if all(l == NO_BABY for l in self.hist) else OK), st.reasons
