from collections import deque
from dataclasses import dataclass

OK, WARNING, ALARM = "OK", "WARNING", "ALARM"


@dataclass
class Rules:
    face_missing_s: float = 5.0     # no face for this long -> ALARM
    danger_posture_s: float = 5.0   # 'dangerous' posture for this long -> ALARM
    warning_posture_s: float = 5.0  # 'warning' posture for this long -> WARNING
    pillow_s: float = 1.0           # pillow seen for this long -> WARNING (0 = immediately)
    ratio: float = 0.8              # share of frames in the window that must be true; tolerates flicker


class SafetyMonitor:
    """Turns per-frame model outputs into OK / WARNING / ALARM using time windows."""

    def __init__(self, rules=None):
        self.rules = rules or Rules()
        r = self.rules
        self.keep = max(r.face_missing_s, r.danger_posture_s, r.warning_posture_s, r.pillow_s) + 1.0
        self.hist = {k: deque() for k in ("face_missing", "dangerous", "warning", "pillow")}
        self.t0 = None

    def _push(self, key, t, value):
        d = self.hist[key]
        d.append((t, bool(value)))
        while d and t - d[0][0] > self.keep:
            d.popleft()

    def _sustained(self, key, t, duration):
        """True if the condition held for at least `ratio` of the last `duration` seconds."""
        if self.t0 is None or t - self.t0 < duration:      # not enough video seen yet
            return False
        window = [v for ts, v in self.hist[key] if t - ts <= duration]
        return bool(window) and sum(window) / len(window) >= self.rules.ratio

    def update(self, t, face_found, posture, pillow_found):
        """t: time in seconds. posture: 'dangerous' | 'warning' | 'safe' | None (unknown).
        Returns (level, reasons)."""
        if self.t0 is None:
            self.t0 = t
        r = self.rules
        self._push("face_missing", t, not face_found)
        self._push("dangerous", t, posture == "dangerous")
        self._push("warning", t, posture == "warning")
        self._push("pillow", t, pillow_found)

        level, reasons = OK, []
        if self._sustained("face_missing", t, r.face_missing_s):
            level = ALARM
            reasons.append(f"no face for {r.face_missing_s:g}s")
        if self._sustained("dangerous", t, r.danger_posture_s):
            level = ALARM
            reasons.append(f"dangerous posture for {r.danger_posture_s:g}s")
        if self._sustained("warning", t, r.warning_posture_s):
            if level != ALARM:
                level = WARNING
            reasons.append(f"warning posture for {r.warning_posture_s:g}s")
        if self._sustained("pillow", t, r.pillow_s):
            if level != ALARM:
                level = WARNING
            reasons.append("pillow detected")
        return level, reasons


if __name__ == "__main__":
    # Self-test: simulated video at 10 fps, no models or camera needed.
    def simulate(name, seconds, expect, face=True, posture="safe", pillow=False):
        monitor = SafetyMonitor()
        level = OK
        for i in range(int(seconds * 10)):
            f = face(i) if callable(face) else face
            level, _ = monitor.update(i / 10, f, posture, pillow)
        status = "ok  " if level == expect else "FAIL"
        print(f"[{status}] {name}: got {level}, expected {expect}")
        assert level == expect

    simulate("normal for 10 s", 10, OK)
    simulate("face missing 4 s", 4, OK, face=False)
    simulate("face missing 6 s", 6, ALARM, face=False)
    simulate("face seen in 1 of 10 frames, 6 s (flicker)", 6, ALARM, face=lambda i: i % 10 == 0)
    simulate("face seen in half the frames, 6 s", 6, OK, face=lambda i: i % 2 == 0)
    simulate("dangerous posture 4 s", 4, OK, posture="dangerous")
    simulate("dangerous posture 6 s", 6, ALARM, posture="dangerous")
    simulate("warning posture 6 s", 6, WARNING, posture="warning")
    simulate("pillow 2 s", 2, WARNING, pillow=True)
    simulate("pillow 0.5 s", 0.5, OK, pillow=True)
    simulate("warning posture + no face 6 s", 6, ALARM, face=False, posture="warning")
    print("All tests passed.")