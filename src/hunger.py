"""Hunger estimate for the SafeSleep web app.

The models cannot see hunger directly (no audio, no mouth/hand-sucking
class), so hunger is estimated from:
  1. Time since the last feeding (parents log feeds in the web app),
     compared with the usual feeding interval for the baby's age.
  2. Two camera cues the existing detectors already support:
     - just woke up: a sleep session ended in the last 15 min
       (babies usually feed after waking),
     - restless: the baby box keeps moving while the baby is on the bed.
     A cue moves the estimate one level up, but only when the baby is at
     least 75% of the way to the next usual feed, so movement alone never
     says "hungry" right after a meal.

Feeding intervals: AAP (healthychildren.org) and CDC guidance -- newborns
every 2-3 h, about every 3-4 h by 2 months, 4-5 h by 6 months; toddlers eat
3 meals + 2-3 snacks. This is an estimate for parents, not a medical rule.
Run this file for a self-test.
"""
import math
from collections import deque
from datetime import datetime, timedelta

# (min_months, max_months_exclusive, label, (min_hours, max_hours) between feeds)
FEED_GUIDE = [
    (0, 1, "Newborn", (2.0, 3.0)),
    (1, 4, "1 to 4 months", (3.0, 4.0)),
    (4, 12, "4 to 12 months", (4.0, 5.0)),
    (12, 10**6, "12 months and up (meals + snacks)", (2.5, 3.5)),
]

FED, SOON, HUNGRY, UNKNOWN = "fed", "soon", "hungry", "unknown"
LEVELS = [FED, SOON, HUNGRY]
LABEL = {FED: "Fed recently", SOON: "Getting hungry", HUNGRY: "Likely hungry",
         UNKNOWN: "No feeding logged yet"}

WOKE_RECENTLY_MIN = 15
CUE_FROM_SHARE = 0.75   # cues only count after 75% of the shortest usual interval


def feed_interval(months):
    for lo, hi, label, hours in FEED_GUIDE:
        if lo <= months < hi:
            return label, hours
    return FEED_GUIDE[-1][2], FEED_GUIDE[-1][3]


class MovementMeter:
    """How much the baby box moves: mean centre shift per second, divided by the
    box diagonal, over the last `window_s` seconds. ~0 = still."""

    def __init__(self, window_s=60.0):
        self.window_s = window_s
        self.hist = deque()   # (t, cx, cy, diag)

    def update(self, t, box):
        """box: (x1, y1, x2, y2) of the baby, or None when no baby is seen."""
        if box is not None:
            x1, y1, x2, y2 = box
            self.hist.append((t, (x1 + x2) / 2, (y1 + y2) / 2, math.hypot(x2 - x1, y2 - y1) or 1))
        while self.hist and t - self.hist[0][0] > self.window_s:
            self.hist.popleft()

    def score(self):
        if len(self.hist) < 2:
            return 0.0
        moved = 0.0
        for (t0, x0, y0, d0), (t1, x1, y1, d1) in zip(self.hist, list(self.hist)[1:]):
            moved += math.hypot(x1 - x0, y1 - y0) / ((d0 + d1) / 2)
        span = self.hist[-1][0] - self.hist[0][0]
        return moved / span if span > 0 else 0.0


def estimate_hunger(months, last_feed, now=None, woke_at=None, restless=False):
    """Returns a dict for the web page.
    last_feed / woke_at: datetimes or None. restless: bool from MovementMeter."""
    now = now or datetime.now()
    band, (lo_h, hi_h) = feed_interval(months)
    out = {"band": band, "interval_hours": [lo_h, hi_h], "cues": []}
    if last_feed is None:
        out.update(level=UNKNOWN, label=LABEL[UNKNOWN], minutes_since_feed=None,
                   next_feed_from=None, next_feed_to=None)
        return out

    since_h = (now - last_feed).total_seconds() / 3600
    level = FED if since_h < lo_h else SOON if since_h < hi_h else HUNGRY

    if since_h >= CUE_FROM_SHARE * lo_h:
        if woke_at and timedelta(0) <= now - woke_at <= timedelta(minutes=WOKE_RECENTLY_MIN):
            out["cues"].append("just woke up")
        if restless:
            out["cues"].append("restless on the bed")
    if out["cues"] and level != HUNGRY:
        level = LEVELS[LEVELS.index(level) + 1]

    out.update(level=level, label=LABEL[level], minutes_since_feed=round(since_h * 60),
               next_feed_from=last_feed + timedelta(hours=lo_h),
               next_feed_to=last_feed + timedelta(hours=hi_h))
    return out


if __name__ == "__main__":
    now = datetime(2026, 12, 1, 12, 0)
    h = lambda **kw: estimate_hunger(now=now, **kw)["level"]
    assert h(months=2, last_feed=None) == UNKNOWN
    assert h(months=2, last_feed=now - timedelta(hours=1)) == FED
    assert h(months=2, last_feed=now - timedelta(hours=3.5)) == SOON
    assert h(months=2, last_feed=now - timedelta(hours=4.5)) == HUNGRY
    # cue right after a feed is ignored
    assert h(months=2, last_feed=now - timedelta(hours=1), restless=True) == FED
    # cue near the next feed moves one level up
    assert h(months=2, last_feed=now - timedelta(hours=2.5), woke_at=now - timedelta(minutes=5)) == SOON
    assert h(months=2, last_feed=now - timedelta(hours=3.2), restless=True) == HUNGRY

    m = MovementMeter(window_s=10)
    for i in range(100):
        m.update(i / 10, (100, 100, 200, 200))
    assert m.score() == 0.0
    for i in range(100, 200):
        x = 100 + (i % 2) * 40           # jumps 40 px every frame
        m.update(i / 10, (x, 100, x + 100, 200))
    assert m.score() > 1.0
    print("hunger self-test passed.")
