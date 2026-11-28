"""Fetch human-annotated pillow / stuffed-toy boxes from Open Images (CC BY 2.0 images, CC BY 4.0 labels).

Writes YOLO labels (class ids of data/objects/data.yaml: 1 pillow, 3 stuffed_toy) to data/raw/oi/{images,labels}.
Only these two classes exist in Open Images; loose_blanket and bumper are NOT available there.

    python src/fetch_openimages.py [max_pillow_images] [max_toy_images]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

OI = Path("data/raw/openimages")
OUT = Path("data/raw/oi")
IDS = {"/m/034c16": ("pillow", 1), "/m/0kmg4": ("stuffed_toy", 3), "/m/0167gd": ("stuffed_toy", 3)}
BED = {"/m/03ssj5", "/m/061hd_"}
COLS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"]


def main():
    n_pillow = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    n_toy = int(sys.argv[2]) if len(sys.argv) > 2 else 700
    parts = []
    for sp, f in (("train", "train-annotations-bbox.csv"), ("validation", "validation-annotations-bbox.csv"), ("test", "test-annotations-bbox.csv")):
        d = pd.read_csv(OI / f, usecols=COLS)
        d = d[d.LabelName.isin(set(IDS) | BED)]
        d["split"] = sp
        parts.append(d)
    d = pd.concat(parts)
    bed_imgs = set(d[d.LabelName.isin(BED)].ImageID)
    d = d[d.LabelName.isin(IDS) & (d.IsGroupOf == 0) & (d.IsDepiction == 0)]
    rng = np.random.default_rng(0)
    chosen = []
    for cls, k in (("pillow", n_pillow), ("stuffed_toy", n_toy)):
        sub = d[d.LabelName.map(lambda x: IDS[x][0]) == cls]
        ids = sub.ImageID.unique()
        pri = [i for i in ids if i in bed_imgs]           # bed scenes first (closest to cribs)
        rest = [i for i in ids if i not in bed_imgs]
        rng.shuffle(rest)
        chosen += (pri + rest)[:k]
    chosen = list(dict.fromkeys(chosen))
    print("images to fetch:", len(chosen))
    split_of = dict(zip(d.ImageID, d.split))
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    def get(i):
        dst = OUT / "images" / f"{i}.jpg"
        if dst.exists():
            return i
        try:
            r = requests.get(f"https://s3.amazonaws.com/open-images-dataset/{split_of[i]}/{i}.jpg", timeout=30)
            if r.status_code != 200:
                return None
            im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return None
            h, w = im.shape[:2]
            s = 960 / max(h, w)
            if s < 1:
                im = cv2.resize(im, (int(w * s), int(h * s)))
            cv2.imwrite(str(dst), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return i
        except Exception:
            return None

    with ThreadPoolExecutor(12) as ex:
        ok = [i for i in ex.map(get, chosen) if i]
    ok = set(ok)
    sub = d[d.ImageID.isin(ok)]
    for i, g in sub.groupby("ImageID"):
        lines = []
        for _, r in g.iterrows():
            cid = IDS[r.LabelName][1]
            lines.append(f"{cid} {(r.XMin + r.XMax) / 2:.6f} {(r.YMin + r.YMax) / 2:.6f} {r.XMax - r.XMin:.6f} {r.YMax - r.YMin:.6f}")
        (OUT / "labels" / f"{i}.txt").write_text("\n".join(lines))
    print("downloaded", len(ok), "images;", len(sub), "boxes")


if __name__ == "__main__":
    main()
