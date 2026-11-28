"""Unit tests for the alarm logic (no models needed).  Run: python -m pytest tests -q   or   python tests/test_alarm_logic.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from alarm_logic import DANGER, NO_BABY, OK, WARNING, AlarmSmoother, judge_frame  # noqa: E402
from utils import load_config  # noqa: E402

CFG = load_config()
BABY = [100, 100, 300, 300]
SAFE = {"back": .9, "side": .05, "stomach": .03, "face_covered": .02}
PRONE = {"back": .1, "side": .1, "stomach": .75, "face_covered": .05}
COVER = {"back": .1, "side": .1, "stomach": .05, "face_covered": .75}


def run(frames, fps=10):
    s = AlarmSmoother(CFG, fps)
    return [s.update(f)[0] for f in frames]


def test_safe_back_is_ok():
    assert set(run([judge_frame(BABY, SAFE, [], CFG)] * 60)) == {OK}


def test_stomach_and_cover_are_danger_frames():
    assert judge_frame(BABY, PRONE, [], CFG).level == DANGER
    assert judge_frame(BABY, COVER, [], CFG).level == DANGER


def test_single_bad_frame_does_not_alarm():
    f = [judge_frame(BABY, SAFE, [], CFG)] * 40
    f[20] = judge_frame(BABY, PRONE, [], CFG)
    assert DANGER not in run(f)


def test_persistent_danger_alarms_then_clears():
    f = [judge_frame(BABY, SAFE, [], CFG)] * 30 + [judge_frame(BABY, PRONE, [], CFG)] * 40 + [judge_frame(BABY, SAFE, [], CFG)] * 60
    out = run(f)
    assert DANGER in out[30:70] and out[-1] == OK


def test_pillow_near_baby_warns_but_far_does_not():
    near = judge_frame(BABY, SAFE, [("pillow", .9, [250, 250, 400, 400])], CFG)
    far = judge_frame(BABY, SAFE, [("pillow", .9, [900, 900, 1000, 1000])], CFG)
    assert near.level == WARNING and far.level == OK


def test_no_baby():
    assert judge_frame(None, None, [], CFG).level == NO_BABY
    assert set(run([judge_frame(None, None, [], CFG)] * 60)) <= {NO_BABY, OK}


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("ok", n)
