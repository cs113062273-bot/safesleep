"""Create SYNTHETIC `face_covered` training images.

No safe, licensed photos of babies with covered faces exist, and such photos must not be staged with a
real infant. So we paste procedurally generated cloth (blanket-like texture, folds, soft irregular edge)
over the nose/mouth region of already-labelled back/side crops. Images stay in the split of their source
crop (no train/val/test leakage). These are synthetic: metrics for this class do NOT reflect real-world
performance. Replace with real/doll footage when available.

    python src/synth_face_cover.py
"""
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/posture")
N = {"train": 110, "val": 25, "test": 25}
rng = np.random.default_rng(42)
random.seed(42)


def cloth(h, w):
    """Random blanket-like texture (BGR uint8)."""
    base = rng.uniform(60, 240, 3)
    base = base * .45 + base.mean() * .55             # mute saturation: real blankets are rarely neon
    if random.random() < .35:                         # pastel / white blankets are most common
        base = np.clip(base * .3 + 170, 0, 255)
    lowf = cv2.resize(rng.normal(0, 1, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    midf = cv2.resize(rng.normal(0, 1, (12, 12)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    xs, ys = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    ang = rng.uniform(0, np.pi)
    folds = np.sin((xs * np.cos(ang) + ys * np.sin(ang)) * rng.uniform(8, 22) + lowf * 2)
    weave = rng.normal(0, 1, (h, w)).astype(np.float32)
    weave = cv2.GaussianBlur(weave, (0, 0), 0.8)
    shade = 1 + 0.18 * folds + 0.10 * midf + 0.05 * weave + 0.08 * lowf
    img = np.clip(base[None, None, :] * shade[..., None], 0, 255)
    if random.random() < .3:                          # printed pattern: dots or stripes
        k = random.choice(["dots", "stripes"])
        col = rng.uniform(0, 255, 3)
        pat = np.zeros((h, w), np.float32)
        step = random.randint(14, 30)
        if k == "dots":
            for y in range(0, h, step):
                for x in range(0, w, step):
                    cv2.circle(pat, (x + (step // 2) * ((y // step) % 2), y), step // 5, 1, -1)
        else:
            pat[:, ::step * 2] = 1
            pat = cv2.GaussianBlur(pat, (0, 0), 2)
        img = img * (1 - .6 * pat[..., None]) + col[None, None, :] * .6 * pat[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def cover(img):
    h, w = img.shape[:2]
    # region over nose and mouth: central, slightly below the middle; occasionally most of the face
    full = random.random() < .35
    cx, cy = w * rng.uniform(.4, .6), h * rng.uniform(.42, .62)
    rw, rh = w * rng.uniform(.28, .5) * (1.2 if full else 1), h * rng.uniform(.2, .36) * (1.25 if full else 1)
    mask = np.zeros((h, w), np.float32)
    pts = []
    for a in np.linspace(0, 2 * np.pi, 14, endpoint=False):     # irregular blob
        r = rng.uniform(.75, 1.15)
        pts.append([cx + np.cos(a) * rw * r, cy + np.sin(a) * rh * r])
    cv2.fillPoly(mask, [np.array(pts, np.int32)], 1.0)
    if random.random() < .6:                                     # blanket continues to the bottom edge
        cv2.rectangle(mask, (int(cx - rw * .8), int(cy)), (int(cx + rw * .8), h), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(2, min(h, w) * .015))[..., None]
    out = img * (1 - mask) + cloth(h, w) * mask
    # soft shadow around the cloth edge
    sh = cv2.GaussianBlur(mask, (0, 0), min(h, w) * .03)[..., None] * (1 - mask)
    out = out * (1 - .25 * sh)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    for split, n in N.items():
        src = [p for c in ("back", "side") for p in (ROOT / split / c).glob("*.jpg")]
        out = ROOT / split / "face_covered"
        out.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(random.sample(src, min(n, len(src)))):
            img = cv2.imread(str(p))
            if img is None or min(img.shape[:2]) < 48:
                continue
            cv2.imwrite(str(out / f"synth_{i:03d}_{p.stem}.jpg"), cover(img))
        print(split, len(list(out.glob("*.jpg"))))


if __name__ == "__main__":
    main()
