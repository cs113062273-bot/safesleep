"""What the face model adds: infant localisation and the time-based "no face visible" rule.

    python src/evaluate_face.py

Three arms on the held-out test split and the external photo set:
  shipped  objects detector -> COCO person -> face-model baby box, face rule off (config default)
  rule     the same, with alarm.face_rule on
  facebox  objects detector -> face-model baby box (no COCO), to compare it with COCO as a fallback
Each photo is fed to SafetyMonitor as a 10-second still video at 2 fps, so the reported state is what
the app would show after holding that scene. CLIP head fitted on the training split, as elsewhere.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alarm_logic import SafetyMonitor  # noqa: E402
from evaluate_external import load_labels  # noqa: E402
from pipeline import SafeSleep  # noqa: E402
from posture_clip import save4  # noqa: E402
from utils import load_config  # noqa: E402

ARMS = ("shipped", "rule", "facebox")


def held(cfg, info, face_rule, seconds=10.0, fps=2):
    mon = SafetyMonitor(dict(cfg, alarm=dict(cfg["alarm"], face_rule=face_rule)))
    level = reasons = None
    for i in range(int(seconds * fps) + 1):
        level, reasons = mon.update(i / fps, info["state"], info["face_found"])
    return level, "; ".join(reasons)


def run(system, frame):
    """Same frame through every arm. Returns {arm: results}."""
    out = {}
    coco = system.coco
    for arm in ARMS:
        system.coco = None if arm == "facebox" else coco
        if arm == "rule":
            info = out["shipped"]["_info"]              # same detections, only the rule differs
        else:
            info = system.analyse(frame)
        probs = info["probs"]
        level, why = held(system.cfg, info, face_rule=arm != "shipped")
        out[arm] = dict(source=info["baby_source"] or "", posture=max(probs, key=probs.get) if probs else "",
                        frame=info["state"].level, held=level, why=why, face=int(bool(info["face_found"])),
                        _info=info)
    system.coco = coco
    for d in out.values():
        del d["_info"]
    return out


def test_items():
    for label in ("back", "side", "stomach"):
        for crop in sorted((Path("data/posture/test") / label).glob("*.jpg")):
            yield Path("data/raw/unsorted") / crop.name, dict(file=crop.name, posture=label, ambiguous="0")


def report(rows, title):
    print(f"\n== {title}: {len(rows)} photos")
    for arm in ("shipped", "facebox"):
        src = Counter(r[f"{arm}_source"] or "none" for r in rows)
        print(f"[{arm:7s}] infant source: " + "  ".join(f"{k}={v}" for k, v in sorted(src.items())))
    miss = [r for r in rows if r["shipped_source"] != "objects"]
    if miss:
        print(f"photos the objects detector misses: {len(miss)}")
        for arm, name in (("shipped", "COCO person first"), ("facebox", "face-model box   ")):
            ok = sum(r[f"{arm}_posture"] == r["label"] for r in miss)
            found = sum(bool(r[f"{arm}_source"]) for r in miss)
            print(f"   {name}  infant found {found}/{len(miss)}, posture correct {ok}/{len(miss)}")
    print("face visible (face model, conf >= thresholds.face_conf):")
    for label in ("back", "side", "stomach"):
        sub = [r for r in rows if r["label"] == label]
        print(f"   {label:8s} {sum(r['shipped_face'] == 1 for r in sub):3d}/{len(sub)}")
    st = [r for r in rows if r["label"] == "stomach"]
    other = [r for r in rows if r["label"] != "stomach"]
    print("after 10 s of the same scene (ALARM count):")
    for arm, name in (("shipped", "face rule off (shipped)"), ("rule", "face rule on           ")):
        a_st = sum(r[f"{arm}_held"] == "ALARM" for r in st)
        a_ot = sum(r[f"{arm}_held"] == "ALARM" for r in other)
        print(f"   {name}  stomach {a_st:3d}/{len(st)}   back/side (false) {a_ot:3d}/{len(other)}")
    nf = [r for r in other if r["rule_held"] == "ALARM" and "face" in r["rule_why"]]
    print(f"   back/side photos where the no-face rule fires: {len(nf)}/{len(other)} "
          f"(back {sum(r['label'] == 'back' for r in nf)}, side {sum(r['label'] == 'side' for r in nf)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, default=Path("data/external/images"))
    ap.add_argument("--labels", type=Path, default=Path("data/external/labels.csv"))
    ap.add_argument("--device", help="CUDA device number or cpu")
    ap.add_argument("--predictions", type=Path, default=Path("results/face.csv"))
    a = ap.parse_args()
    cfg = load_config()
    if a.device is not None:
        cfg["device"] = a.device
    if not Path(cfg["models"]["face"]).exists():
        raise SystemExit(f"{cfg['models']['face']} not found")
    clip_device = "cpu" if cfg["device"] == "cpu" else f"cuda:{cfg['device']}"
    sets = {"test": list(test_items()), "external": load_labels(a.labels, a.images)}
    rows = []
    with TemporaryDirectory() as tmp:
        weights = Path(tmp) / "posture_clip.joblib"
        save4(["train"], weights, device=clip_device)
        cfg["models"]["posture_clip"] = str(weights)
        system = SafeSleep(cfg, fps=1)
        for name, items in sets.items():
            for path, r in items:
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f"Cannot read {path}")
                res = run(system, frame)
                row = dict(set=name, file=r["file"], label=r["posture"], ambiguous=r["ambiguous"])
                for arm, d in res.items():
                    row.update({f"{arm}_{k}": v for k, v in d.items()})
                rows.append(row)
    for name in sets:
        report([r for r in rows if r["set"] == name], name)
    report([r for r in rows if r["set"] == "external" and r["ambiguous"] == "0"], "external, unambiguous only")
    with a.predictions.open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
