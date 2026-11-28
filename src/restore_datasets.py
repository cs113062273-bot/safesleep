"""Restore the exact labelled snapshot from the public image hosts."""

import argparse
import csv
import hashlib
import random
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import requests

from synth_face_cover import N, cover
from utils import OBJECT_CLASSES, ROOT

MIRROR_URL = "https://github.com/cs113062273-bot/safesleep/releases/download/repro-data-v1/wikimedia-snapshot.zip"


def pixel_hash(image):
    if image is None:
        return None
    shape = str(image.shape).encode("ascii")
    return hashlib.sha256(shape + image.tobytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def fetch(path, url, expected, *, open_images=False):
    if path.is_file():
        if pixel_hash(cv2.imread(str(path))) == expected:
            return
        raise ValueError(f"{path} has changed. Move it aside and try again.")
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=(10, 30), headers={
                "User-Agent": "safesleep-student-project/0.1 (educational ML project)",
            })
            response.raise_for_status()
            content = response.content
            if open_images:
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("image could not be decoded")
                h, w = image.shape[:2]
                scale = 960 / max(h, w)
                if scale < 1:
                    image = cv2.resize(image, (int(w * scale), int(h * scale)))
                content = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        except (requests.RequestException, ValueError) as error:
            if attempt == 2:
                raise RuntimeError(f"{path.name} could not be fetched from {url}: {error}") from error
            time.sleep(2 ** attempt)
            continue
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if pixel_hash(image) != expected:
            raise ValueError(f"{path.name} at {url} does not match the labelled snapshot")
        save(path, content)
        return


def restore_mirror(folder, originals, inputs):
    names = sorted(name for name in originals if inputs[name]["mirror"] and not (folder / name).is_file())
    if not names:
        return
    response = requests.get(MIRROR_URL, timeout=(10, 60))
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        for name in names:
            payload = archive.read(name)
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if pixel_hash(image) != inputs[name]["pixel_sha256"]:
                raise ValueError(f"{name} in the Wikimedia mirror differs from the original snapshot")
            save(folder / name, payload)


def restore_posture(data, rows):
    crops = {}
    for row in rows:
        if row["label"] == "face_covered":
            continue
        name, split, label = row["file"], row["split"], row["label"]
        source = cv2.imread(str(data / "raw/unsorted" / name))
        left, top, right, bottom = (int(row[key]) for key in ("left", "top", "right", "bottom"))
        target = data / "posture" / split / label / name
        payload = cv2.imencode(".jpg", source[top:bottom, left:right])[1].tobytes()
        write_posture_image(target, payload, row["pixel_sha256"])
        if label in ("back", "side"):
            crops[split, name] = target

    for split, count in N.items():
        synthetic = [row for row in rows if row["split"] == split and row["label"] == "face_covered"]
        population = sum(key[0] == split for key in crops)
        # The original run sampled filenames before drawing the overlays. The manifest
        # records their exact order, while this draw advances the original random stream.
        random.sample(range(population), min(count, population))
        for row in synthetic:
            image = cv2.imread(str(crops[split, row["source"]]))
            target = data / "posture" / split / "face_covered" / row["file"]
            payload = cv2.imencode(".jpg", cover(image))[1].tobytes()
            write_posture_image(target, payload, row["pixel_sha256"])


def write_posture_image(target, payload, expected):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if pixel_hash(image) != expected:
        raise ValueError(f"{target} differs from the original snapshot. Check the OpenCV and NumPy versions.")
    save(target, payload)


def write_objects(data, rows):
    base = data / "objects2"
    for row in rows:
        split = row["split"]
        name = row["file"]
        if not row["url"]:
            source = data / "raw/unsorted" / name
            save(base / "images" / split / name, source.read_bytes())
        label = base / "labels" / split / Path(name).with_suffix(".txt")
        save(label, row["boxes"].encode("ascii"))
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(OBJECT_CLASSES))
    config = f"path: {base.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    save(base / "data.yaml", config.encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", "posture", "objects"), default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = args.data_dir
    snapshot = ROOT / "data/snapshot"
    sources = {row["file"]: row["url"] for row in read_rows(ROOT / "data/sources.csv")}
    inputs = {row["file"]: row for row in read_rows(snapshot / "originals.csv")}
    posture = read_rows(snapshot / "posture.csv") if args.dataset != "objects" else []
    objects = read_rows(snapshot / "objects.csv") if args.dataset != "posture" else []
    originals = {row["source"] for row in posture}
    originals.update(row["file"] for row in objects if not row["url"])
    raw = data / "raw/unsorted"
    restore_mirror(raw, originals, inputs)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        fetches = {
            executor.submit(fetch, raw / name, sources[name], inputs[name]["pixel_sha256"])
            for name in sorted(originals)
        }
        for row in objects:
            if row["url"]:
                path = data / "objects2/images" / row["split"] / row["file"]
                fetches.add(executor.submit(fetch, path, row["url"], row["pixel_sha256"], open_images=True))
        print(f"Checking or downloading {len(fetches)} source images", flush=True)
        for task in as_completed(fetches):
            try:
                task.result()
            except (RuntimeError, ValueError) as error:
                failures.append(str(error))
    if failures:
        raise SystemExit("\n".join([f"{len(failures)} source images could not be restored:", *sorted(failures)]))
    if posture:
        restore_posture(data, posture)
        print("Posture images", dict(Counter(row["split"] for row in posture)))
    if objects:
        write_objects(data, objects)
        print("Object images", dict(Counter(row["split"] for row in objects)))


if __name__ == "__main__":
    main()
