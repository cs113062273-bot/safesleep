"""Per-frame judgement, then time-window rules that decide when to warn or alarm.

judge_frame() looks at ONE frame and returns OK / WARNING / DANGER / NO_BABY.
SafetyMonitor turns a stream of frames into OK / WARNING / ALARM / NO_BABY, so one bad frame never
triggers an alarm. Each rule fires when its condition holds in at least `on_ratio` of the frames of
its window and clears when that share drops below `clear_ratio`.

| Rule                       | Frame condition                        | Level   |
| danger_seconds             | stomach or face covered (DANGER frame) | ALARM   |
| face_missing_seconds       | infant found, but no face visible      | ALARM   |
| warning_seconds            | hazard object near infant, or side     | WARNING |
The face rule needs the face model (models.face) and alarm.face_rule: true; it is off by default
(see README: on our test photos it adds more false alarms than it catches).
"""
from collections import deque
from dataclasses import dataclass, field

from utils import HAZARD_OBJECTS, near

OK, WARNING, DANGER, ALARM, NO_BABY = "OK", "WARNING", "DANGER", "ALARM", "NO_BABY"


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


class SafetyMonitor:
    """Time-window rules over judge_frame() output. Time comes from the caller (video time or wall clock),
    so the rules behave the same at any frame rate or stride."""

    def __init__(self, cfg):
        a = cfg["alarm"]
        self.windows = {"danger": a["danger_seconds"], "face_missing": a["face_missing_seconds"],
                        "warning": a["warning_seconds"]}
        self.on, self.off = a["on_ratio"], a["clear_ratio"]
        self.face_rule = a.get("face_rule", False)
        self.keep = max(self.windows.values()) + 1.0
        self.hist = {k: deque() for k in self.windows}
        self.active = dict.fromkeys(self.windows, False)
        self.reasons = {"danger": [], "warning": []}
        self.t0 = None

    def _push(self, key, t, value):
        d = self.hist[key]
        d.append((t, bool(value)))
        while d and t - d[0][0] > self.keep:
            d.popleft()

    def _rule(self, key, t):
        """Updates and returns whether a rule is firing, with hysteresis."""
        duration = self.windows[key]
        if t - self.t0 < duration:                       # not enough video seen yet
            return False
        window = [v for ts, v in self.hist[key] if t - ts <= duration]
        share = sum(window) / len(window) if window else 0.0
        if not self.active[key] and share >= self.on:
            self.active[key] = True
        elif self.active[key] and share < self.off:
            self.active[key] = False
        return self.active[key]

    def update(self, t, state, face_found=None):
        """t: seconds. state: FrameState from judge_frame. face_found: True/False, or None without a face model.
        Returns (level, reasons)."""
        if self.t0 is None:
            self.t0 = t
        baby = state.level != NO_BABY or bool(face_found)
        self._push("danger", t, state.level == DANGER)
        self._push("warning", t, state.level in (WARNING, DANGER))
        self._push("face_missing", t, face_found is False and baby)
        if state.level == DANGER:
            self.reasons["danger"] = state.reasons
        if state.level in (WARNING, DANGER):
            self.reasons["warning"] = state.reasons

        level, reasons = OK, []
        if self._rule("danger", t):
            level, reasons = ALARM, list(self.reasons["danger"])
        if self.face_rule and face_found is not None and self._rule("face_missing", t):
            level = ALARM
            reasons.append(f"no face visible for {self.windows['face_missing']:g}s")
        if self._rule("warning", t) and level == OK:
            level, reasons = WARNING, list(self.reasons["warning"])
        if level == OK and not baby:
            level = NO_BABY
        return level, reasons
