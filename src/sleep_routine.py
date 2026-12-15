"""Sleep routine for the SafeSleep web app.

Two parts:
  1. SLEEP_GUIDE + estimate_sleep(): age-based expectations, taken from
     "The New Parent's Guide to Naps" (Brightest Beginning) summary table.
  2. SleepTracker: turns "is the baby on the bed?" (per frame) into sleep
     sessions. Rule from the project brief: baby detected on the bed = asleep.

No models are used here; the web app feeds in what the existing face/baby
detector already finds. Run this file for a self-test.
"""
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class AgeBand:
    min_months: float
    max_months: float          # exclusive
    label: str
    naps_per_day: tuple        # (min, max)
    nap_minutes: tuple         # (min, max) length of one nap
    wake_window_minutes: tuple # (min, max) awake time between sleeps
    total_hours: tuple         # (min, max) total sleep in 24 h
    note: str


# Values come from the nap guide's summary table. Where the guide gives a
# schedule rather than a number (e.g. "awake 2 h, then 3 h, then 4+ h"), the
# range covers the whole schedule.
SLEEP_GUIDE = [
    AgeBand(0, 3, "Newborn to 3 months", (4, 5), (20, 180), (45, 120), (14, 17),
            "Naps are irregular, from 20 minutes to a few hours. No set schedule yet."),
    AgeBand(3, 6, "3 to 6 months", (3, 5), (30, 45), (120, 150), (12, 15),
            "Short 30-45 min catnaps; naps get longer around 5-6 months."),
    AgeBand(6, 9, "6 to 9 months", (2, 3), (60, 120), (120, 240), (12, 15),
            "Moving from 3 naps to 2. A late-afternoon third nap is shorter (30-45 min)."),
    AgeBand(9, 12, "9 to 12 months", (2, 2), (60, 120), (120, 240), (12, 15),
            "2 naps: morning 1-1.5 h, afternoon 1.5-2 h."),
    AgeBand(12, 18, "12 to 18 months", (1, 2), (60, 180), (120, 360), (12, 15),
            "Moving from 2 naps to 1 (most often around 15 months)."),
    AgeBand(18, 10**6, "18 months and up", (0, 1), (90, 180), (240, 360), (12, 15),
            "One midday nap of 1.5-3 h; most toddlers stop napping at 3-4 years."),
]

NIGHT_START_HOUR = 18   # a sleep that starts 18:00-05:59 is treated as night sleep
NIGHT_END_HOUR = 6


def age_in_months(birth_date, today=None):
    """birth_date: datetime.date. Returns age in months as a float (30.44 days per month)."""
    today = today or datetime.now().date()
    return max(0.0, (today - birth_date).days / 30.44)


def band_for_age(months):
    for band in SLEEP_GUIDE:
        if band.min_months <= months < band.max_months:
            return band
    return SLEEP_GUIDE[-1]


def is_night(dt):
    return dt.hour >= NIGHT_START_HOUR or dt.hour < NIGHT_END_HOUR


def estimate_sleep(months, start):
    """Expected length of a sleep that began at `start` (datetime).

    Day sleep -> the guide's nap length for the age.
    Night sleep -> the guide gives no night length, so it is derived:
    total sleep in 24 h minus the typical nap total (both midpoints), +/- 1 h.
    Newborns (0-3 months) sleep on demand day and night, so they always get
    the nap range.
    Returns dict(kind, min_minutes, max_minutes, typical_minutes, band).
    """
    band = band_for_age(months)
    lo, hi = band.nap_minutes
    kind = "nap"
    if is_night(start) and band.min_months >= 3:
        kind = "night"
        naps_mid = sum(band.naps_per_day) / 2
        nap_mid_h = sum(band.nap_minutes) / 2 / 60
        night_h = sum(band.total_hours) / 2 - naps_mid * nap_mid_h
        lo, hi = (night_h - 1) * 60, (night_h + 1) * 60
    return {"kind": kind, "min_minutes": round(lo), "max_minutes": round(hi),
            "typical_minutes": round((lo + hi) / 2), "band": band}


def next_sleep_window(months, woke_at):
    """When the next sleep is likely, from the guide's awake-time between naps."""
    lo, hi = band_for_age(months).wake_window_minutes
    return woke_at + timedelta(minutes=lo), woke_at + timedelta(minutes=hi)


class SleepTracker:
    """Per-frame 'baby on bed?' -> sleep sessions.

    The detector flickers, so presence is smoothed like alarm_logic.py does:
      - asleep once the baby is seen in >= `ratio` of frames over the last `sleep_after_s`
      - awake once the baby is (almost) not seen for `wake_after_s` (default 5 min):
        at most (1 - ratio) of frames, so a rare false detection doesn't keep the sleep going
    The start is back-dated by `sleep_after_s` (the baby was already there).
    The end is the last frame the baby was seen, not when the 5 minutes ran out.

    Callbacks (optional) let the web app save sessions:
      on_start(start_dt) -> session id
      on_end(session_id, start_dt, end_dt, keep: bool)  keep=False if shorter than min_sleep_s
    """

    def __init__(self, sleep_after_s=60.0, wake_after_s=300.0, min_sleep_s=120.0,
                 ratio=0.8, on_start=None, on_end=None):
        self.sleep_after_s, self.wake_after_s = sleep_after_s, wake_after_s
        self.min_sleep_s, self.ratio = min_sleep_s, ratio
        self.on_start, self.on_end = on_start, on_end
        self.hist = deque()           # (t, present)
        self.t0 = None
        self.asleep = False
        self.start_dt = None
        self.session_id = None
        self.last_wake_dt = None
        self.last_seen = None          # (t, wall-clock datetime) of the last frame with the baby

    def _share(self, t, window):
        vals = [p for ts, p in self.hist if t - ts <= window]
        return sum(vals) / len(vals) if vals else 0.0

    def update(self, t, now, present):
        """t: seconds (video time or monotonic clock). now: wall-clock datetime.
        present: baby (or its face) detected on the bed in this frame."""
        if self.t0 is None:
            self.t0 = t
        self.hist.append((t, bool(present)))
        if present:
            self.last_seen = (t, now)
        keep = max(self.sleep_after_s, self.wake_after_s) + 1
        while self.hist and t - self.hist[0][0] > keep:
            self.hist.popleft()

        if not self.asleep:
            if t - self.t0 >= self.sleep_after_s and \
                    self._share(t, self.sleep_after_s) >= self.ratio:
                self.asleep = True
                self.t_asleep = t
                self.start_dt = now - timedelta(seconds=self.sleep_after_s)
                self.session_id = self.on_start(self.start_dt) if self.on_start else None
        elif t - self.t_asleep >= self.wake_after_s and \
                self._share(t, self.wake_after_s) <= 1 - self.ratio:
            self.finish(self.last_seen[1] if self.last_seen else now - timedelta(seconds=self.wake_after_s))
        return self.asleep

    def leave(self, now):
        """Parent pressed Leave: the sleep ends now, and the presence history is
        cleared so the baby still being in view for a few seconds doesn't start a new sleep."""
        self.finish(now)
        self.hist.clear()
        self.t0 = None
        self.last_seen = None

    def finish(self, end_dt):
        """End the current sleep (also used when the camera stops)."""
        if not self.asleep:
            return
        long_enough = (end_dt - self.start_dt).total_seconds() >= self.min_sleep_s
        if self.on_end:
            self.on_end(self.session_id, self.start_dt, end_dt, long_enough)
        if long_enough:
            self.last_wake_dt = end_dt
        self.asleep, self.start_dt, self.session_id = False, None, None


if __name__ == "__main__":
    from datetime import date

    # Age bands
    assert band_for_age(1).label == "Newborn to 3 months"
    assert band_for_age(7.5).label == "6 to 9 months"
    assert band_for_age(40).label == "18 months and up"
    assert round(age_in_months(date(2026, 1, 1), date(2026, 7, 2))) == 6

    # Estimates
    day = estimate_sleep(10, datetime(2026, 12, 1, 13, 0))
    assert day["kind"] == "nap" and (day["min_minutes"], day["max_minutes"]) == (60, 120)
    night = estimate_sleep(10, datetime(2026, 12, 1, 19, 30))
    assert night["kind"] == "night" and 600 <= night["typical_minutes"] <= 720, night
    assert estimate_sleep(1, datetime(2026, 12, 1, 22, 0))["kind"] == "nap"  # newborn: on demand

    # Tracker: 10 fps, baby arrives at 10 s, stays 300 s, leaves.
    log = []
    tr = SleepTracker(sleep_after_s=60, wake_after_s=300, min_sleep_s=120,
                      on_start=lambda s: log.append(("start", s)) or 1,
                      on_end=lambda i, s, e, k: log.append(("end", s, e, k)))
    base = datetime(2026, 12, 1, 13, 0, 0)
    for i in range(0, 700 * 10):
        t = i / 10
        present = 10 <= t < 310 and i % 7 != 0          # ~86% detections (flicker)
        tr.update(t, base + timedelta(seconds=t), present)
    assert [e[0] for e in log] == ["start", "end"], log
    start, end, kept = log[1][1], log[1][2], log[1][3]
    assert kept and abs((end - base).total_seconds() - 310) < 1, end    # ends at the last sighting

    # Baby gone only 4 min -> still the same sleep.
    log.clear()
    tr = SleepTracker(on_start=lambda s: log.append("start") or 1, on_end=lambda i, s, e, k: log.append("end"))
    for i in range(0, 900 * 10):
        t = i / 10
        tr.update(t, base + timedelta(seconds=t), not (200 <= t < 440) and t < 700)
    assert log == ["start"] and tr.asleep, log    # 4 min gap did not end the sleep

    # Short visit (90 s) -> session is not kept.
    log.clear()
    tr = SleepTracker(on_start=lambda s: 1, on_end=lambda i, s, e, k: log.append(k))
    for i in range(0, 500 * 10):
        t = i / 10
        tr.update(t, base + timedelta(seconds=t), 0 <= t < 90)
    assert log == [False], log
    print("sleep_routine self-test passed.")
