"""face_baby_det_v5: train on colour + IR + "hard IR" (dark, low contrast, blurry, noisy),
then compare v3 / v4 / v5 on a hard-IR val set. One figure with 3 confusion matrices + F1.

Dataset <out>/face_v5 (data/face is not changed):
  train     : every image 3x -> colour, "_ir" grayscale, "_hard" hard-IR
  val       : colour + "_ir" only (picks best.pt; hard images kept out so the
              hard-IR test below is unseen by all three models)
  val_hardir: the 20 val images as hard IR (different random seed than train)

Run from the project root:
  python src/train_face_baby_v5_hardir.py
"""
import argparse
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap
from ultralytics import YOLO

SRC = Path("data/face")
NAMES = None  # set in main()


def to_ir(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def to_hard_ir(img, rng):
    """Grayscale + random darkening, contrast loss, blur and sensor noise
    (what a cheap IR camera gives in a dark room)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = rng.uniform(0.25, 0.6)              # squash the tonal range
    mean = rng.uniform(35, 90)                     # dark overall brightness
    g = (g - g.mean()) * contrast + mean
    k = int(rng.choice([3, 5, 7, 9]))              # blur strength
    g = cv2.GaussianBlur(g, (k, k), 0)
    g += rng.normal(0, rng.uniform(4, 12), g.shape)  # grain
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def add(data, img_path, split, name, img):
    cv2.imwrite(str(data / "images" / split / f"{name}.jpg"), img)
    lbl = SRC / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
    dst = data / "labels" / split / f"{name}.txt"
    shutil.copy(lbl, dst) if lbl.exists() else dst.write_text("")


def write_yaml(data, val_dir):
    cfg = {"path": str(data), "train": "images/train", "val": val_dir, "names": NAMES}
    p = data / f"{Path(val_dir).name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def f1(cm):
    tp = cm[0, 0] + cm[1, 1]
    fp = cm[0].sum() - cm[0, 0] + cm[1].sum() - cm[1, 1]
    fn = cm[:, 0].sum() - cm[0, 0] + cm[:, 1].sum() - cm[1, 1]
    return 2 * tp / (2 * tp + fp + fn)


def main():
    global NAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".", help="datasets go to <out>/face_v5, weights to <out>/models")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    data, runs = out / "face_v5", out / "models"
    NAMES = yaml.safe_load((SRC / "face.yaml").read_text())["names"]

    # ---- build datasets (rebuilt every run; fixed seeds -> identical images) ----
    for s in ("train", "val", "val_hardir"):
        for kind in ("images", "labels"):
            d = data / kind / s
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    rng_train, rng_val = np.random.default_rng(0), np.random.default_rng(1)
    for p in sorted((SRC / "images/train").iterdir()):
        img = cv2.imread(str(p))
        add(data, p, "train", p.stem, img)
        add(data, p, "train", p.stem + "_ir", to_ir(img))
        add(data, p, "train", p.stem + "_hard", to_hard_ir(img, rng_train))
    previews = []
    for p in sorted((SRC / "images/val").iterdir()):
        img = cv2.imread(str(p))
        add(data, p, "val", p.stem, img)
        add(data, p, "val", p.stem + "_ir", to_ir(img))
        hard = to_hard_ir(img, rng_val)
        add(data, p, "val_hardir", p.stem + "_hard", hard)
        previews.append((img, hard))
    train_yaml, hard_yaml = write_yaml(data, "images/val"), write_yaml(data, "images/val_hardir")
    for s in ("train", "val", "val_hardir"):
        print(f"{s:>10}: {len(list((data / 'images' / s).iterdir()))} images")

    # before/after preview of 4 val images: colour | hard IR
    rows = []
    for img, hard in previews[:4]:
        w = int(img.shape[1] * 300 / img.shape[0])
        rows.append(np.hstack([cv2.resize(img, (w, 300)), cv2.resize(hard, (w, 300))]))
    W = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    cv2.imwrite(str(data / "before_after_hardir.jpg"), np.vstack(rows))

    # ---- train v5 (same settings as v3/v4) ----
    v5 = runs / "face_baby_det_v5" / "weights" / "best.pt"
    if not args.skip_train:
        YOLO("yolov8n.pt").train(data=str(train_yaml), epochs=args.epochs, imgsz=640, batch=16,
                                 seed=0, device=0, workers=2, project=str(runs),
                                 name="face_baby_det_v5", exist_ok=True)

    # ---- evaluate v3 / v4 / v5 on hard IR val ----
    models = {"v3": str(runs / "face_baby_det_v3" / "weights" / "best.pt"),
              "v4": str(runs / "face_baby_det_v4" / "weights" / "best.pt"),
              "v5": str(v5)}
    cms = {}
    for name, w in models.items():
        r = YOLO(w).val(data=str(hard_yaml), conf=0.25, project=str(runs),
                        name=f"cmp_{name}_val_hardir", exist_ok=True, verbose=False)
        cms[name] = r.confusion_matrix.matrix.astype(int)  # plots=True needed to fill it
        print(name, "F1 %.2f" % f1(cms[name]), cms[name].tolist())

    # ---- one figure: 3 confusion matrices, F1 in titles ----
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    labels = ["face", "baby", "background"]
    n_obj = int(max(cms["v3"][:, 0].sum(), cms["v3"][:, 1].sum()))
    plt.rcParams.update({"font.family": "Arial", "text.color": "#191919",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), constrained_layout=True)
    for ax, (name, cm) in zip(axes, cms.items()):
        shown = cm.astype(float)
        shown[2, 2] = np.nan                         # background/background not counted
        im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=n_obj)
        ax.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, color="#efefef"))
        for i in range(3):
            for j in range(3):
                if (i, j) != (2, 2):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                            fontweight="bold" if i == j else "normal",
                            color="white" if cm[i, j] >= n_obj / 2 else "#191919")
        for k in (0.5, 1.5):
            ax.axhline(k, color="white", lw=2)
            ax.axvline(k, color="white", lw=2)
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{name}   (F1 {f1(cm):.2f})", fontsize=13, fontweight="bold")
        ax.set_xlabel("True")
    axes[0].set_ylabel("Predicted")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("count", color="#666666")
    fig.suptitle("Hard-IR val (dark, low contrast, blurry), 20 images, conf = 0.25\n"
                 "v3: colour   ·   v4: colour + IR   ·   v5: colour + IR + hard IR", fontsize=13)
    fig_path = out / "confusion_matrices_v3_v4_v5_hardir.png"
    fig.savefig(fig_path, dpi=150, facecolor="white")
    print("figure:", fig_path)


if __name__ == "__main__":
    main()
