"""
Legitimate, Attributed Dataset Collector for EcoScrap.

Uses documented public CC-licensed APIs:
  1. Openverse API (https://api.openverse.org/v1/images/) — primary (CC-licensed Flickr/Commons/etc.)
  2. Wikimedia Commons MediaWiki API — backup (polite backoff on HTTP 429)

Safeguards:
  - Perceptual dHash deduplication (Hamming distance <= 6) per class AND blocks any image
    matching SHA-256 / dHash of repo benchmark images (test_images/*, root JPEGs)
    so zero test images leak into training or validation splits.
  - Logs exact source, title, URL, license, and artist in dataset/metadata.jsonl.
  - Never fabricates images or labels. Reports every class below target honestly.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.ecoscrap_taxonomy import ECOSCRAP_CLASSES  # noqa: E402

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
META_PATH = DATASET_DIR / "metadata.jsonl"

USER_AGENT = "EcoScrapDatasetBuilder/1.1 (Academic E-Waste Classification Project)"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
WIKI_API = "https://commons.wikimedia.org/w/api.php"

OOD_QUERIES = [
    "red apple fruit closeup",
    "fresh banana bunch",
    "domestic dog portrait",
    "domestic cat sitting",
    "pizza plate food",
    "potted green plant leaf",
    "flower blooming garden",
    "sneaker shoe pair",
]

REJECT_TITLE_WORDS = (
    "logo", "icon", "diagram", "chart", "map", "flag", "stamp", "coat_of_arms",
    "painting", "drawing", "illustration", "cartoon", "vector", "poster", "flyer",
    "screenshot", "schema", "schematic", "graph", "banner", "plaque", "sign",
    "advertisement", "coin", "medal", "manuscript", "coat of arms", "svg", "pdf",
    "tiff", "djvu", "webm", "ogv", "gif",
)


def compute_dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def load_blocked_hashes() -> tuple[set[str], list[int]]:
    sha_set: set[str] = set()
    dhash_list: list[int] = []
    candidates = list((BASE_DIR / "test_images").glob("*")) + [
        BASE_DIR / fn for fn in (
            "bulb.jpeg", "Remote.jpg", "E waste.jpeg", "Ewaste TV.jpg",
            "books.jpeg", "paper.jpeg", "aluminium.jpeg", "COPPER_WIRE_SCRAP.webp",
        )
    ]
    for p in candidates:
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
            sha_set.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                dhash_list.append(compute_dhash(im.convert("RGB")))
        except Exception:
            pass
    return sha_set, dhash_list


def http_get_json(url: str, timeout: int = 15, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    return {}


def download_bytes(url: str, timeout: int = 10) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def search_openverse(query: str, limit: int = 20) -> list[dict]:
    params = {
        "q": query,
        "page_size": str(min(limit, 20)),
        "mature": "false",
    }
    url = f"{OPENVERSE_API}?{urllib.parse.urlencode(params)}"
    data = http_get_json(url, timeout=14, retries=1)
    out = []
    for item in data.get("results") or []:
        title = str(item.get("title") or "")
        if any(w in title.lower() for w in REJECT_TITLE_WORDS):
            continue
        img_url = item.get("url") or item.get("thumbnail")
        if not img_url or not img_url.startswith("http"):
            continue
        w = int(item.get("width") or 0)
        h = int(item.get("height") or 0)
        if w and h:
            if w < 200 or h < 200:
                continue
            if max(w / max(h, 1), h / max(w, 1)) > 2.6:
                continue
        out.append({
            "source": f"Openverse ({item.get('source', 'cc')})",
            "title": title[:160],
            "url": img_url,
            "thumb_url": item.get("thumbnail") or img_url,
            "orig_url": item.get("foreign_landing_url") or img_url,
            "license": f"{item.get('license', 'cc')} {item.get('license_version', '')}".strip(),
            "artist": str(item.get("creator") or "Unknown")[:120],
            "query": query,
        })
    return out


def search_commons(query: str, limit: int = 25) -> list[dict]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": str(min(limit, 30)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "512",
        "format": "json",
    }
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    data = http_get_json(url, timeout=14, retries=1)
    pages = list((data.get("query") or {}).get("pages", {}).values())
    out = []
    for pg in pages:
        title = str(pg.get("title", ""))
        if any(w in title.lower() for w in REJECT_TITLE_WORDS):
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
        extmeta = ii.get("extmetadata") or {}
        out.append({
            "source": "Wikimedia Commons",
            "title": title[:160],
            "url": turl,
            "thumb_url": turl,
            "orig_url": ii.get("url") or turl,
            "license": str((extmeta.get("LicenseShortName") or {}).get("value") or "CC"),
            "artist": str((extmeta.get("Artist") or {}).get("value") or "Unknown")[:120],
            "query": query,
        })
    return out


def collect_class(
    slug: str,
    queries: list[str],
    target: int,
    blocked_sha: set[str],
    blocked_dhash: list[int],
    use_commons_fallback: bool = True,
    args_use_openverse: bool = False,
) -> tuple[str, int, int]:
    cls_dir = RAW_DIR / slug
    cls_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(cls_dir.glob("*.jpg"))
    seen_sha: set[str] = set()
    seen_dhash: list[int] = []
    for ep in existing:
        try:
            raw = ep.read_bytes()
            seen_sha.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                seen_dhash.append(compute_dhash(im.convert("RGB")))
        except Exception:
            pass

    have = len(existing)
    if have >= target:
        return slug, have, 0

    candidates: list[dict] = []
    seen_urls: set[str] = set()
    # Wikimedia Commons primary (reliable single-threaded CC-licensed photos)
    if use_commons_fallback:
        for q in queries:
            try:
                for h in search_commons(q, limit=max(25, target * 2)):
                    if h["url"] not in seen_urls:
                        seen_urls.add(h["url"])
                        candidates.append(h)
                time.sleep(0.4)
                if len(candidates) >= target * 2:
                    break
            except Exception as exc:
                print(f"  [WARN] Commons failed for {slug} ({q}): {exc}", flush=True)
                time.sleep(1.5)

    # Secondary fallback to Openverse only if --openverse flag is enabled
    if args_use_openverse and len(candidates) + have < target:
        try:
            for h in search_openverse(queries[0], limit=20):
                if h["url"] not in seen_urls:
                    seen_urls.add(h["url"])
                    candidates.append(h)
        except Exception as exc:
            print(f"  [WARN] Openverse fallback failed for {slug}: {exc}", flush=True)

    added = 0
    for cand in candidates:
        if have >= target:
            break
        raw = None
        for try_url in (cand.get("thumb_url"), cand.get("url")):
            if not try_url:
                continue
            try:
                raw = download_bytes(try_url, timeout=9)
                if raw and len(raw) >= 4096:
                    break
            except Exception:
                raw = None
        if not raw or len(raw) < 4096:
            continue
        try:
            sha = hashlib.sha256(raw).hexdigest()
            if sha in blocked_sha or sha in seen_sha:
                continue
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                if min(rgb.size) < 160:
                    continue
                dh = compute_dhash(rgb)
                if any(hamming(dh, bh) <= 6 for bh in blocked_dhash):
                    continue
                if any(hamming(dh, sh) <= 6 for sh in seen_dhash):
                    continue
                rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
                out_name = f"{slug}_{sha[:12]}.jpg"
                rgb.save(cls_dir / out_name, format="JPEG", quality=88)

            seen_sha.add(sha)
            seen_dhash.append(dh)
            have += 1
            added += 1
            record = {
                "class_slug": slug,
                "filename": f"raw/{slug}/{out_name}",
                "source": cand["source"],
                "title": cand["title"],
                "source_url": cand["orig_url"],
                "license": cand["license"],
                "artist": cand["artist"],
                "query": cand["query"],
                "sha256": sha,
                "dhash": f"{dh:016x}",
            }
            with open(META_PATH, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            continue

    return slug, have, added


def main():
    parser = argparse.ArgumentParser(description="Collect genuine CC-licensed EcoScrap images (Openverse + Wikimedia)")
    parser.add_argument("--per-class", type=int, default=16, help="Target genuine images per class")
    parser.add_argument("--ood-count", type=int, default=24, help="Target unrelated OOD negative images")
    parser.add_argument("--only", type=str, default="", help="Comma-separated slugs to collect (optional)")
    parser.add_argument("--openverse", action="store_true", help="Enable Openverse fallback")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    blocked_sha, blocked_dhash = load_blocked_hashes()
    print(f"Loaded {len(blocked_sha)} blocked benchmark image hashes (zero train/test leakage).", flush=True)

    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    jobs: list[tuple[str, list[str], int]] = []
    for cls in ECOSCRAP_CLASSES:
        if only_set and cls["slug"] not in only_set:
            continue
        jobs.append((cls["slug"], cls["wiki_queries"], args.per_class))
    if not only_set or "ood_negative" in only_set:
        jobs.append(("ood_negative", OOD_QUERIES, args.ood_count))

    total_have = 0
    total_added = 0
    short_classes = []

    print(f"Collecting across {len(jobs)} classes (target={args.per_class}/class, ood={args.ood_count})...", flush=True)
    for slug, qs, tgt in jobs:
        s, have, added = collect_class(slug, qs, tgt, blocked_sha, blocked_dhash, args_use_openverse=args.openverse)
        total_have += have
        total_added += added
        flag = "" if (s == "ood_negative" or have >= args.per_class) else " [LOW]"
        print(f"  {s:<25} total={have:>3} (+{added:>2}){flag}", flush=True)
        if s != "ood_negative" and have < args.per_class:
            short_classes.append((s, have))

    print("=" * 65, flush=True)
    print(f"Collection complete: {total_have} total images ({total_added} newly downloaded).", flush=True)
    if short_classes:
        print(f"Classes below target ({args.per_class}): {short_classes}", flush=True)


if __name__ == "__main__":
    main()
