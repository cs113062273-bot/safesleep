"""CLIP-feature + logistic-regression posture classifier (strong in the small-data regime).

    python src/posture_clip.py eval     # train on data/posture train -> report val/test (real images only)
    python src/posture_clip.py fit      # train the four-class head on train and save it
Features: CLIP image embedding (original + horizontally flipped, averaged).
"""
import csv
import sys
from pathlib import Path

import clip
import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

ROOT = Path("data/posture")
CLASSES = ["back", "side", "stomach"]          # real classes; face_covered is added from synthetic data
MODEL = "ViT-B/32"
_cache = {}


def load(model_name=MODEL, device=None):
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    key = model_name, device
    if key not in _cache:
        _cache[key] = clip.load(model_name, device=device)
    return _cache[key]


@torch.no_grad()
def embed(bgr_list, model_name=MODEL, device=None):
    m, pre = load(model_name, device)
    device = next(m.parameters()).device
    batch_size = 64 if device.type == "cuda" else 4
    out = []
    for i in range(0, len(bgr_list), batch_size):
        batch = bgr_list[i:i + batch_size]
        ims = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) for b in batch]
        x = torch.stack([pre(im) for im in ims]).to(device)
        xf = torch.stack([pre(im.transpose(Image.FLIP_LEFT_RIGHT)) for im in ims]).to(device)
        f = (m.encode_image(x).float() + m.encode_image(xf).float()) / 2
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out)


def gather(splits, classes, real_only=False, model_name=MODEL, device=None):
    X, y, names = [], [], []
    for sp in splits:
        for ci, c in enumerate(classes):
            for p in sorted((ROOT / sp / c).glob("*.jpg")):
                if real_only and p.name.startswith("synth_"):
                    continue
                im = cv2.imread(str(p))
                if im is None:
                    raise ValueError(f"Cannot read {p}")
                X.append(im)
                y.append(ci)
                names.append(p.name)
    if not X:
        raise ValueError(f"No images in {ROOT} for splits {splits}. Run src/restore_datasets.py first.")
    return embed(X, model_name, device), np.array(y), names


def report(tag, y, pred, classes):
    cm = np.zeros((len(classes),) * 2, int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    print(f"[{tag}] n={len(y)} acc={np.trace(cm) / len(y):.3f}  confusion rows=truth cols=pred {classes}")
    print(cm)
    for i, c in enumerate(classes):
        print(f"   {c:8s} recall={cm[i, i] / max(1, cm[i].sum()):.2f} precision={cm[i, i] / max(1, cm[:, i].sum()):.2f}")


def group_of(name, g):
    stem = name.split("_", 2)[-1] if name.startswith("synth_") else name
    return g.get(stem, stem)


def cv_eval(C=2.0, model_name=MODEL, folds=5):
    """Grouped (by author) K-fold CV over ALL real labelled crops; also the stomach-vs-rest binary view."""
    from sklearn.model_selection import GroupKFold
    g = {}
    for r in csv.DictReader(open("data/sources.csv", encoding="utf-8")):
        g[r["file"]] = (r["author"] or r["page"] or r["file"]).strip().lower()
    X, y, names = gather(["train", "val", "test"], CLASSES, model_name=model_name)
    groups = [group_of(n, g) for n in names]
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(folds).split(X, y, groups):
        c = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X[tr], y[tr])
        pred[te] = c.predict(X[te])
    report(f"CV {model_name} C={C}", y, pred, CLASSES)
    st = CLASSES.index("stomach")
    rec = ((pred == st) & (y == st)).sum() / (y == st).sum()
    fa = ((pred == st) & (y != st)).sum() / (y != st).sum()
    print(f"   stomach-vs-rest: recall={rec:.2f} false-alarm={fa:.2f}")
    return X, y, groups


ALL4 = ["back", "face_covered", "side", "stomach"]        # same (alphabetical) order as the YOLO classifier


def train4(splits, model_name="ViT-L/14", C=8.0, device=None):
    X, y, _ = gather(splits, ALL4, model_name=model_name, device=device)
    return LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(X, y)


def save4(splits, path="models/posture_clip.joblib", model_name="ViT-L/14", C=8.0, device=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(clf=train4(splits, model_name, C, device), model=model_name, classes=ALL4), path)


class ClipPosture:
    """Runtime wrapper: crop (BGR) -> {class: prob}."""

    def __init__(self, path="models/posture_clip.joblib", device=None):
        d = joblib.load(path)
        self.clf, self.model_name, self.classes = d["clf"], d["model"], d["classes"]
        self.device = device
        load(self.model_name, self.device)

    def probs(self, crop):
        p = self.clf.predict_proba(embed([crop], self.model_name, self.device))[0]
        return {c: float(v) for c, v in zip(self.classes, p)}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "eval"
    if mode == "fit":
        save4(["train"])
        return
    if mode != "eval":
        raise SystemExit("Usage: python src/posture_clip.py [eval [C] | fit]")
    Xtr, ytr, _ = gather(["train"], CLASSES)
    strength = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    clf = LogisticRegression(C=strength, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
    for split in ("val", "test"):
        X, y, _ = gather([split], CLASSES)
        report(split, y, clf.predict(X), CLASSES)


if __name__ == "__main__":
    main()
