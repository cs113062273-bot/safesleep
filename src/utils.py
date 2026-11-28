"""Small shared helpers."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
POSTURE_CLASSES = ["back", "face_covered", "side", "stomach"]       # alphabetical = YOLO-cls order
OBJECT_CLASSES = ["baby", "pillow", "loose_blanket", "stuffed_toy", "bumper"]
HAZARD_OBJECTS = {"pillow", "loose_blanket", "stuffed_toy", "bumper"}


def load_config(path=None):
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def near(obj, baby, margin):
    """True if the object box overlaps the baby box expanded by `margin` (fraction of its size)."""
    bw, bh = baby[2] - baby[0], baby[3] - baby[1]
    grown = [baby[0] - margin * bw, baby[1] - margin * bh, baby[2] + margin * bw, baby[3] + margin * bh]
    return not (obj[2] < grown[0] or obj[0] > grown[2] or obj[3] < grown[1] or obj[1] > grown[3])
