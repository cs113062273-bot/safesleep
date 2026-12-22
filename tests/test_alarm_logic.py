"""Unit tests for the alarm logic (no models needed).  Run: python -m pytest tests -q   or   python tests/test_alarm_logic.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from alarm_logic import ALARM, DANGER, NO_BABY, OK, WARNING, SafetyMonitor, judge_frame  # noqa: E402
from utils import load_config  # noqa: E402

CFG = load_config()
CFG["alarm"]["face_rule"] = True        # face tests below exercise the rule itself
BABY = [100, 100, 300, 300]
SAFE = {"back": .9, "side": .05, "stomach": .03, "face_covered": .02}
PRONE = {"back": .1, "side": .1, "stomach": .75, "face_covered": .05}
COVER = {"back": .1, "side": .1, "stomach": .05, "face_covered": .75}
PILLOW_NEAR = [("pillow", .9, [250, 250, 400, 400])]


def run(frames, faces=None, fps=10, cfg=CFG):
    """frames: FrameStates at `fps`; faces: per-frame True/False, or None for no face model."""
    m = SafetyMonitor(cfg)
    faces = faces or [None] * len(frames)
    return [m.update(i / fps, f, face)[0] for i, (f, face) in enumerate(zip(frames, faces))]


def frames(probs, seconds, objects=(), fps=10):
    return [judge_frame(BABY, probs, list(objects), CFG)] * int(seconds * fps)


def test_safe_back_is_ok():
    assert set(run(frames(SAFE, 6))) == {OK}


def test_stomach_and_cover_are_danger_frames():
    assert judge_frame(BABY, PRONE, [], CFG).level == DANGER
    assert judge_frame(BABY, COVER, [], CFG).level == DANGER


def test_single_bad_frame_does_not_alarm():
    f = frames(SAFE, 4)
    f[20] = judge_frame(BABY, PRONE, [], CFG)
    assert ALARM not in run(f)


def test_short_danger_does_not_alarm():
    assert run(frames(PRONE, 2.5))[-1] == OK


def test_persistent_danger_alarms_then_clears():
    out = run(frames(SAFE, 3) + frames(PRONE, 4) + frames(SAFE, 6))
    assert ALARM in out[30:70] and out[-1] == OK


def test_pillow_near_baby_warns_but_far_does_not():
    near = judge_frame(BABY, SAFE, PILLOW_NEAR, CFG)
    far = judge_frame(BABY, SAFE, [("pillow", .9, [900, 900, 1000, 1000])], CFG)
    assert near.level == WARNING and far.level == OK
    assert run(frames(SAFE, 4, PILLOW_NEAR))[-1] == WARNING


def test_no_baby():
    assert judge_frame(None, None, [], CFG).level == NO_BABY
    assert set(run([judge_frame(None, None, [], CFG)] * 60)) == {NO_BABY}


def test_face_missing_alarms_after_its_window():
    f = frames(SAFE, 6)
    out = run(f, faces=[False] * len(f))
    assert out[39] == OK and out[-1] == ALARM          # 4 s: not yet; 6 s: alarm


def test_face_flicker_still_alarms_but_half_visible_does_not():
    f = frames(SAFE, 6)
    assert run(f, faces=[i % 10 == 0 for i in range(len(f))])[-1] == ALARM
    assert run(f, faces=[i % 2 == 0 for i in range(len(f))])[-1] == OK


def test_face_rule_off_without_face_model_or_baby():
    assert run(frames(SAFE, 6))[-1] == OK                                  # faces=None
    empty = [judge_frame(None, None, [], CFG)] * 60
    assert run(empty, faces=[False] * 60)[-1] == NO_BABY                   # empty bed stays quiet
    off = dict(CFG, alarm=dict(CFG["alarm"], face_rule=False))
    f = frames(SAFE, 6)
    assert run(f, faces=[False] * len(f), cfg=off)[-1] == OK                # switched off in config


def test_alarm_outranks_warning():
    f = frames(SAFE, 6, PILLOW_NEAR)
    assert run(f, faces=[False] * len(f))[-1] == ALARM


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            fn()
            print("ok", n)
