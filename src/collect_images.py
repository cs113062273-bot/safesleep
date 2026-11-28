"""Collect CC-licensed candidate images from Wikimedia Commons and Openverse.

Everything downloaded goes to data/raw/unsorted/ and every image is recorded in
data/sources.csv (url, license, author, query). Only CC / public-domain licences are kept.

    python src/collect_images.py
"""
import csv
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OUT = Path("data/raw/unsorted")
SRC_CSV = Path("data/sources.csv")
H = {"User-Agent": "safesleep-student-project/0.1 (educational ML project)"}
OK_LIC = re.compile(r"(cc[- ]by|cc0|public domain|pd)", re.I)
BAD_LIC = re.compile(r"(\bnd\b|-nd)", re.I)  # no-derivatives: we crop, so skip

QUERIES = [
    "baby sleeping", "infant sleeping", "newborn sleeping", "baby sleeping on back",
    "baby sleeping on stomach", "baby prone sleeping", "baby sleeping on side",
    "baby sleeping crib", "baby asleep blanket", "sleeping infant face", "baby asleep bed",
    "baby in cot", "baby sleeping pillow", "baby sleeping teddy bear", "crib bumper baby",
    "swaddled baby", "baby bassinet", "baby sleeping covered blanket", "toddler sleeping bed",
    "baby sleeping cradle", "baby sleeping stuffed toy", "crib with pillow", "nursery crib",
    "baby sleeping sack", "infant supine", "baby lying on tummy", "baby sleeping hat",
    "doll in crib", "baby doll sleeping", "baby sleeping cot mobile", "sleeping baby face",
    "baby sleeping mother", "baby nap", "twins sleeping", "baby lying down",
]


def commons(q, limit=100):
    out, cont, pages = [], {}, 0
    while len(out) < limit and pages < 4:
        pages += 1
        p = {"action": "query", "format": "json", "generator": "search", "gsrsearch": q,
             "gsrnamespace": 6, "gsrlimit": 50, "prop": "imageinfo",
             "iiprop": "url|extmetadata|mime", "iiurlwidth": 960, **cont}
        r = requests.get("https://commons.wikimedia.org/w/api.php", params=p, headers=H, timeout=30)
        if r.status_code != 200:
            break
        j = r.json()
        for pg in j.get("query", {}).get("pages", {}).values():
            ii = (pg.get("imageinfo") or [{}])[0]
            if ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            md = ii.get("extmetadata", {})
            lic = md.get("LicenseShortName", {}).get("value", "")
            if not OK_LIC.search(lic) or BAD_LIC.search(lic):
                continue
            out.append(dict(url=ii.get("thumburl") or ii["url"], page=ii.get("descriptionurl", ""),
                            license=lic, author=re.sub("<[^>]+>", "", md.get("Artist", {}).get("value", ""))[:80],
                            title=pg["title"], source="commons", query=q))
        if "continue" not in j:
            break
        cont = j["continue"]
    return out


def openverse(q, limit=100):
    out = []
    for page in range(1, limit // 20 + 1):
        r = requests.get("https://api.openverse.org/v1/images/",
                         params={"q": q, "page_size": 20, "page": page, "mature": "false",
                                 "license_type": "all-cc,commercial,modification"},
                         headers=H, timeout=30)
        if r.status_code != 200:
            break
        for x in r.json().get("results", []):
            lic = f"{x['license']}-{x.get('license_version', '')}".upper()
            if BAD_LIC.search(x["license"]):
                continue
            out.append(dict(url=x["url"], page=x.get("foreign_landing_url", ""), license="CC " + lic,
                            author=(x.get("creator") or "")[:80], title=x.get("title", ""),
                            source="openverse", query=q))
    return out


def download(rec):
    name = hashlib.md5(rec["url"].encode()).hexdigest()[:16] + ".jpg"
    dest = OUT / name
    rec["file"] = name
    if dest.exists():
        return rec
    try:
        r = requests.get(rec["url"], headers=H, timeout=30)
        if r.status_code != 200 or len(r.content) < 8000:
            return None
        dest.write_bytes(r.content)
        return rec
    except Exception:
        return None


def main():
    import sys
    queries = sys.argv[1:] or QUERIES
    OUT.mkdir(parents=True, exist_ok=True)
    recs, seen = [], set()
    for q in queries:
        for fn in (commons, openverse):
            try:
                for r in fn(q):
                    if r["url"] not in seen:
                        seen.add(r["url"])
                        recs.append(r)
            except Exception as e:
                print("skip", fn.__name__, q, e)
        print(f"{q!r}: total candidates {len(recs)}", flush=True)
        time.sleep(0.5)
    with ThreadPoolExecutor(8) as ex:
        done = [r for r in ex.map(download, recs) if r]
    new = not SRC_CSV.exists()
    with open(SRC_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["file", "source", "license", "author", "title", "page", "url", "query"], extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(done)
    print("downloaded", len(done))


if __name__ == "__main__":
    main()
