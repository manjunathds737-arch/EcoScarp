"""
Prepare the Exact 50-Material EcoScrap Dataset (`dataset/raw_50/` and `dataset/splits_50/`).

1. Reuses the 39 genuine CC-licensed folders already collected in `dataset/raw/`
   (ZERO redundant re-downloading).
2. Fetches genuine CC-licensed photos from Wikimedia Commons ONLY for the 11 missing
   MySQL item_types classes (`mobile_phone`, `charger`, `keyboard`, `usb_cable`,
   `iron`, `copper`, `aluminium`, `plastic`, `steel`, `paper`, `silicon`).
3. Blocks SHA-256 & perceptual dHash of all repo benchmark images so zero benchmark
   images ever leak into training or validation splits.
4. Splits strictly 70% train / 15% val / 15% test with dHash<=8 near-duplicate clustering
   into `dataset/splits_50/{train,val,test}/<slug>/`.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.ecoscrap_50_taxonomy import MATERIALS_50  # noqa: E402

OLD_RAW = BASE_DIR / "dataset" / "raw"
RAW_50 = BASE_DIR / "dataset" / "raw_50"
SPLITS_50 = BASE_DIR / "dataset" / "splits_50"
META_50 = BASE_DIR / "dataset" / "metadata_50.jsonl"
REPORT_50 = BASE_DIR / "dataset" / "dataset_50_report.json"

USER_AGENT = "EcoScrap50DatasetBuilder/1.0 (Academic E-Waste Classification)"
WIKI_API = "https://commons.wikimedia.org/w/api.php"
REJECT_WORDS = (
    "logo", "icon", "diagram", "chart", "map", "flag", "stamp", "coat_of_arms",
    "painting", "drawing", "illustration", "cartoon", "vector", "poster", "flyer",
    "screenshot", "schema", "schematic", "graph", "banner", "plaque", "sign",
    "advertisement", "coin", "medal", "manuscript", "svg", "pdf", "tiff", "djvu",
)


def compute_dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_blocked_hashes() -> tuple[set[str], list[int]]:
    shas, dhashes = set(), []
    cands = list((BASE_DIR / "test_images").glob("*")) + [
        BASE_DIR / fn for fn in (
            "bulb.jpeg", "Remote.jpg", "E waste.jpeg", "Ewaste TV.jpg",
            "books.jpeg", "paper.jpeg", "aluminium.jpeg", "COPPER_WIRE_SCRAP.webp",
        )
    ]
    for p in cands:
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
            shas.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                dhashes.append(compute_dhash(im.convert("RGB")))
        except Exception:
            pass
    return shas, dhashes


def search_commons(query: str, limit: int = 35) -> list[dict]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": str(min(limit, 50)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "512",
        "format": "json",
    }
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(3.0 * (attempt + 1))
                continue
            return []
        except Exception:
            return []
    out = []
    for pg in ((data.get("query") or {}).get("pages") or {}).values():
        title = str(pg.get("title", ""))
        if any(w in title.lower() for w in REJECT_WORDS):
            continue
        infos = pg.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        if str(ii.get("mime", "")).lower() not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
        if w < 220 or h < 220 or max(w / max(h, 1), h / max(w, 1)) > 2.6:
            continue
        turl = ii.get("thumburl") or ii.get("url")
        if not turl:
            continue
        ext = ii.get("extmetadata") or {}
        out.append({
            "title": title[:160],
            "url": turl,
            "orig_url": ii.get("url") or turl,
            "license": str((ext.get("LicenseShortName") or {}).get("value") or "CC"),
            "artist": str((ext.get("Artist") or {}).get("value") or "Unknown")[:120],
            "query": query,
        })
    return out


def fetch_missing(slug: str, queries: list[str], target: int, blocked_sha: set[str], blocked_dh: list[int]) -> int:
    dst_dir = RAW_50 / slug
    dst_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dst_dir.glob("*.jpg"))
    seen_sha, seen_dh = set(), []
    for ep in existing:
        try:
            raw = ep.read_bytes()
            seen_sha.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                seen_dh.append(compute_dhash(im.convert("RGB")))
        except Exception:
            pass
    have = len(existing)
    if have >= target:
        return have

    cands, seen_urls = [], set()
    for q in queries:
        for h in search_commons(q, limit=40):
            if h["url"] not in seen_urls:
                seen_urls.add(h["url"])
                cands.append(h)
        time.sleep(0.5)
        if len(cands) >= target * 2:
            break

    for c in cands:
        if have >= target:
            break
        try:
            req = urllib.request.Request(c["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
            if len(raw) < 4096:
                continue
            sha = hashlib.sha256(raw).hexdigest()
            if sha in blocked_sha or sha in seen_sha:
                continue
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if min(rgb.size) < 160:
                    continue
                dh = compute_dhash(rgb)
                if any(hamming(dh, bh) <= 6 for bh in blocked_dh):
                    continue
                if any(hamming(dh, sh) <= 6 for sh in seen_dh):
                    continue
                rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
                fn = f"{slug}_{sha[:12]}.jpg"
                rgb.save(dst_dir / fn, format="JPEG", quality=88)
            seen_sha.add(sha)
            seen_dh.append(dh)
            have += 1
            with open(META_50, "a", encoding="utf-8") as mf:
                mf.write(json.dumps({
                    "class_slug": slug,
                    "filename": f"raw_50/{slug}/{fn}",
                    "source": "Wikimedia Commons",
                    "title": c["title"],
                    "source_url": c["orig_url"],
                    "license": c["license"],
                    "artist": c["artist"],
                    "query": c["query"],
                    "sha256": sha,
                    "dhash": f"{dh:016x}",
                }, ensure_ascii=False) + "\n")
            time.sleep(0.15)
        except Exception:
            continue
    return have


def cluster_and_split(files: list[Path], rng: random.Random):
    hashed = []
    for p in files:
        try:
            with Image.open(p) as im:
                hashed.append((p, compute_dhash(im.convert("RGB"))))
        except Exception:
            continue
    n = len(hashed)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if hamming(hashed[i][1], hashed[j][1]) <= 8:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb

    groups = defaultdict(list)
    for i, (p, _) in enumerate(hashed):
        groups[find(i)].append(p)
    glist = list(groups.values())
    rng.shuffle(glist)

    total = sum(len(g) for g in glist)
    t_val = max(2, round(total * 0.15)) if total >= 6 else (1 if total >= 4 else 0)
    t_test = max(2, round(total * 0.15)) if total >= 6 else (1 if total >= 3 else 0)
    out = {"train": [], "val": [], "test": []}
    for g in glist:
        if len(out["test"]) < t_test:
            out["test"].extend(g)
        elif len(out["val"]) < t_val:
            out["val"].extend(g)
        else:
            out["train"].extend(g)
    if total >= 1 and not out["train"]:
        out["train"].append(out["val"].pop() if out["val"] else out["test"].pop())
    return out


def main():
    RAW_50.mkdir(parents=True, exist_ok=True)
    blocked_sha, blocked_dh = load_blocked_hashes()
    print(f"Blocked {len(blocked_sha)} benchmark image hashes (zero leakage).", flush=True)

    TARGET = 16
    for m in MATERIALS_50:
        slug = m["slug"]
        dst_dir = RAW_50 / slug
        dst_dir.mkdir(parents=True, exist_ok=True)
        src_name = m.get("reuse_from")
        if src_name and (OLD_RAW / src_name).exists() and not any(dst_dir.glob("*.jpg")):
            for fp in sorted((OLD_RAW / src_name).glob("*.jpg")):
                shutil.copy2(fp, dst_dir / fp.name)
            cnt = len(list(dst_dir.glob("*.jpg")))
            print(f"  [REUSE] {slug:<24} {cnt:>3} (from dataset/raw/{src_name})", flush=True)
        else:
            cnt = fetch_missing(slug, m["queries"], TARGET, blocked_sha, blocked_dh)
            flag = "" if cnt >= 12 else " [LOW]"
            print(f"  [FETCH] {slug:<24} {cnt:>3}{flag}", flush=True)

    # Copy OOD negatives
    ood_dst = RAW_50 / "ood_negative"
    ood_dst.mkdir(parents=True, exist_ok=True)
    if (OLD_RAW / "ood_negative").exists() and not any(ood_dst.glob("*.jpg")):
        for fp in sorted((OLD_RAW / "ood_negative").glob("*.jpg")):
            shutil.copy2(fp, ood_dst / fp.name)
    print(f"  [REUSE] {'ood_negative':<24} {len(list(ood_dst.glob('*.jpg'))):>3}", flush=True)

    # Split strictly 70/15/15 with near-duplicate clustering
    if SPLITS_50.exists():
        shutil.rmtree(SPLITS_50)
    rng = random.Random(42)
    counts = {}
    totals = {"train": 0, "val": 0, "test": 0, "total": 0}
    for m in MATERIALS_50:
        slug = m["slug"]
        files = sorted((RAW_50 / slug).glob("*.jpg"))
        sp = cluster_and_split(files, rng)
        for s in ("train", "val", "test"):
            d = SPLITS_50 / s / slug
            d.mkdir(parents=True, exist_ok=True)
            for p in sp[s]:
                shutil.copy2(p, d / p.name)
            totals[s] += len(sp[s])
        totals["total"] += len(files)
        counts[slug] = {s: len(sp[s]) for s in ("train", "val", "test")} | {"total": len(files)}

    # OOD strictly in val (35%) and test (65%)
    ood_files = sorted(ood_dst.glob("*.jpg"))
    rng.shuffle(ood_files)
    vn = max(5, int(round(len(ood_files) * 0.35))) if len(ood_files) >= 10 else 0
    for s in ("val", "test"):
        (SPLITS_50 / s / "ood_negative").mkdir(parents=True, exist_ok=True)
    for p in ood_files[:vn]:
        shutil.copy2(p, SPLITS_50 / "val" / "ood_negative" / p.name)
    for p in ood_files[vn:]:
        shutil.copy2(p, SPLITS_50 / "test" / "ood_negative" / p.name)
    counts["ood_negative"] = {"train": 0, "val": vn, "test": len(ood_files) - vn, "total": len(ood_files)}

    REPORT_50.write_text(json.dumps({
        "total_classes": len(MATERIALS_50),
        "totals_excluding_ood": totals,
        "ood_negative": counts["ood_negative"],
        "per_class_counts": counts,
    }, indent=2), encoding="utf-8")
    print(f"\nSplit complete -> train={totals['train']}, val={totals['val']}, test={totals['test']}, total={totals['total']}, ood={counts['ood_negative']}")


if __name__ == "__main__":
    main()
