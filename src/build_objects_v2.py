"""Objects dataset v2: human-labelled Open Images (pillow, stuffed_toy) + baby photos.

    python src/build_objects_v2.py oi_only      # stage 1 dataset: Open Images only  -> data/objects_oi/
    python src/build_objects_v2.py relabel      # stage-1 detector re-labels pillow/toy on the baby photos
    python src/build_objects_v2.py final        # merged dataset -> data/objects2/

Splits: Open Images images by id hash (80/10/10); baby photos by author (same rule as build_datasets.py).
"""
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_datasets import OBJ_CONF, OBJ_IDS, UNSORTED, WORK, _iou, groups, split_of  # noqa: E402

OI = Path("data/raw/oi")
NAMES = "\n".join(f"  {i}: {n}" for n, i in OBJ_IDS.items())


def oi_split(i):
    h = int(hashlib.md5(i.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 20 else "train"


def write_yaml(out):
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{NAMES}\n")


def add_oi(out, counter):
    for lbl in sorted((OI / "labels").glob("*.txt")):
        sp = oi_split(lbl.stem)
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(OI / "images" / f"{lbl.stem}.jpg", out / "images" / sp / f"oi_{lbl.stem}.jpg")
        shutil.copy(lbl, out / "labels" / sp / f"oi_{lbl.stem}.txt")
        counter[sp] += 1


def oi_only():
    out = Path("data/objects_oi")
    shutil.rmtree(out, ignore_errors=True)
    c = Counter()
    add_oi(out, c)
    write_yaml(out)
    print(dict(c))


def relabel():
    """Run the stage-1 detector on baby photos; keep confident pillow / stuffed_toy boxes."""
    from ultralytics import YOLO
    m = YOLO("models/objects_oi/weights/best.pt")
    names = [p.name for p in UNSORTED.glob("*.jpg")]
    out = {}
    for i in range(0, len(names), 32):
        b = names[i:i + 32]
        for n, r in zip(b, m.predict([str(UNSORTED / x) for x in b], conf=0.35, imgsz=640, device=0, verbose=False)):
            out[n] = [dict(cls=r.names[int(c)], conf=float(s), box=[float(v) for v in bx])
                      for bx, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    (WORK / "boxes_stage1.json").write_text(json.dumps(out))
    print("relabelled", len(out), "images;", sum(len(v) for v in out.values()), "boxes")


def final():
    boxes = json.loads((WORK / "boxes.json").read_text())
    stage1 = json.loads((WORK / "boxes_stage1.json").read_text())
    drop = set((WORK / "object_drop.txt").read_text().split()) if (WORK / "object_drop.txt").exists() else set()
    g = groups()
    out = Path("data/objects2")
    shutil.rmtree(out, ignore_errors=True)
    cnt, per = Counter(), Counter()
    for name, v in boxes.items():
        if name in drop:
            continue
        w, h = v["size"]
        # baby + loose_blanket (+bumper) from the zero-shot teacher; pillow/toy from the stage-1 detector
        dets = [d for d in v["dets"] if d["cls"] in ("baby", "loose_blanket", "bumper") and d["conf"] >= OBJ_CONF[d["cls"]]]
        dets += [d for d in stage1.get(name, []) if d["conf"] >= 0.45]
        keep = []
        for d in sorted(dets, key=lambda d: -d["conf"]):
            if d["cls"] == "baby" and any(k["cls"] == "baby" for k in keep):
                continue
            if any(k["cls"] == d["cls"] and _iou(k["box"], d["box"]) > 0.5 for k in keep):
                continue
            keep.append(d)
        if not any(k["cls"] == "baby" for k in keep):
            continue
        sp = split_of(g.get(name, name))
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        shutil.copy(UNSORTED / name, out / "images" / sp / name)
        lines = []
        for d in keep:
            x1, y1, x2, y2 = d["box"]
            x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
            lines.append(f"{OBJ_IDS[d['cls']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            per[(sp, d["cls"])] += 1
        (out / "labels" / sp / (Path(name).stem + ".txt")).write_text("\n".join(lines))
        cnt[sp] += 1
    oi = Counter()
    add_oi(out, oi)
    write_yaml(out)
    print("baby photos", dict(cnt), "| open-images", dict(oi))
    for k, v in sorted(per.items()):
        print(k, v)


if __name__ == "__main__":
    {"oi_only": oi_only, "relabel": relabel, "final": final}[sys.argv[1]]()
