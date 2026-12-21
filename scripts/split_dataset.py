"""
Leak-Free Dataset Splitter for EcoScrap (70% Train / 15% Val / 15% Test).

Groups near-duplicate images via 64-bit perceptual dHash (Hamming distance <= 8)
so that near-duplicates or crops from the same source photograph always land in
the SAME split (never leaking between train, val, and test).

Outputs:
  - dataset/splits/{train,val,test}/<class_slug>/*.jpg
  - dataset/splits_manifest.json
  - dataset/dataset_report.json (exact counts + classes below 300-image goal)
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.ecoscrap_taxonomy import ECOSCRAP_CLASSES  # noqa: E402

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"
SPLITS_DIR = DATASET_DIR / "splits"
MANIFEST_PATH = DATASET_DIR / "splits_manifest.json"
REPORT_PATH = DATASET_DIR / "dataset_report.json"

TARGET_MIN_FULL = 300
TARGET_MAX_FULL = 500
SEED = 42


def compute_dhash(img_path: Path) -> int:
    with Image.open(img_path) as im:
        g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(g, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        bits = 0
        for b in diff.flatten():
            bits = (bits << 1) | int(b)
        return bits


def cluster_near_duplicates(items: list[tuple[Path, int]], max_dist: int = 8) -> list[list[Path]]:
    """Union-Find clustering over perceptual hashes to keep near-duplicates together."""
    n = len(items)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        hi = items[i][1]
        for j in range(i + 1, n):
            if (hi ^ items[j][1]).bit_count() <= max_dist:
                union(i, j)

    groups: dict[int, list[Path]] = defaultdict(list)
    for i, (p, _) in enumerate(items):
        groups[find(i)].append(p)
    return list(groups.values())


def main():
    rng = random.Random(SEED)
    if SPLITS_DIR.exists():
        shutil.rmtree(SPLITS_DIR)
    for split in ("train", "val", "test"):
        (SPLITS_DIR / split).mkdir(parents=True, exist_ok=True)

    manifest: dict[str, dict[str, list[str]]] = {"train": {}, "val": {}, "test": {}}
    class_counts: dict[str, dict[str, int]] = {}
    need_more_data: list[dict] = []

    all_slugs = [c["slug"] for c in ECOSCRAP_CLASSES]
    if (RAW_DIR / "ood_negative").exists():
        all_slugs.append("ood_negative")

    totals = {"train": 0, "val": 0, "test": 0, "total": 0}

    for slug in all_slugs:
        src_dir = RAW_DIR / slug
        files = sorted(
            p for p in src_dir.glob("*")
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        ) if src_dir.exists() else []

        # Ensure directories exist for all 50 classes even if empty
        for split in ("train", "val", "test"):
            (SPLITS_DIR / split / slug).mkdir(parents=True, exist_ok=True)
            manifest[split][slug] = []

        if slug == "ood_negative":
            # Keep OOD negative images strictly in test (never train the 50-class head on OOD!)
            for p in files:
                dst = SPLITS_DIR / "test" / slug / p.name
                shutil.copy2(p, dst)
                manifest["test"][slug].append(f"splits/test/{slug}/{p.name}")
            # Reserve ~30% for val OOD threshold calibration if enough exist
            class_counts[slug] = {"train": 0, "val": 0, "test": len(files), "total": len(files)}
            if len(files) >= 10:
                rng.shuffle(files)
                val_n = max(3, int(round(len(files) * 0.35)))
                for p in files[:val_n]:
                    (SPLITS_DIR / "test" / slug / p.name).unlink(missing_ok=True)
                    manifest["test"][slug].remove(f"splits/test/{slug}/{p.name}")
                    shutil.copy2(p, SPLITS_DIR / "val" / slug / p.name)
                    manifest["val"][slug].append(f"splits/val/{slug}/{p.name}")
                class_counts[slug] = {"train": 0, "val": val_n, "test": len(files) - val_n, "total": len(files)}
            continue

        hashed: list[tuple[Path, int]] = []
        for p in files:
            try:
                hashed.append((p, compute_dhash(p)))
            except Exception:
                continue

        groups = cluster_near_duplicates(hashed, max_dist=8)
        rng.shuffle(groups)

        n_total = sum(len(g) for g in groups)
        t_val = max(1, round(n_total * 0.15)) if n_total >= 4 else 0
        t_test = max(1, round(n_total * 0.15)) if n_total >= 3 else 0
        if n_total == 2:
            t_val, t_test = 0, 1

        split_groups: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
        for g in groups:
            if len(split_groups["test"]) < t_test and (len(split_groups["test"]) + len(g)) <= max(t_test, 1) + 1:
                target_split = "test"
            elif len(split_groups["val"]) < t_val and (len(split_groups["val"]) + len(g)) <= max(t_val, 1) + 1:
                target_split = "val"
            else:
                target_split = "train"
            split_groups[target_split].extend(g)

        # Guarantee at least 1 image in train when n_total >= 1
        if n_total >= 1 and not split_groups["train"]:
            moved = split_groups["val"].pop() if split_groups["val"] else split_groups["test"].pop()
            split_groups["train"].append(moved)

        for split in ("train", "val", "test"):
            for p in split_groups[split]:
                shutil.copy2(p, SPLITS_DIR / split / slug / p.name)
                manifest[split][slug].append(f"splits/{split}/{slug}/{p.name}")
            totals[split] += len(split_groups[split])
        totals["total"] += n_total

        class_counts[slug] = {
            "train": len(split_groups["train"]),
            "val": len(split_groups["val"]),
            "test": len(split_groups["test"]),
            "total": n_total,
        }
        if n_total < TARGET_MIN_FULL:
            need_more_data.append({
                "slug": slug,
                "current_count": n_total,
                "recommended_target": f"{TARGET_MIN_FULL}-{TARGET_MAX_FULL}",
                "deficit_to_300": TARGET_MIN_FULL - n_total,
            })

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {
        "num_classes": len(ECOSCRAP_CLASSES),
        "split_policy": "70% train / 15% val / 15% test (dHash<=8 cluster-grouped, zero leakage)",
        "totals_excluding_ood": totals,
        "ood_negative": class_counts.get("ood_negative", {"val": 0, "test": 0, "total": 0}),
        "per_class_counts": class_counts,
        "classes_below_300_target_count": len(need_more_data),
        "classes_below_300_target": need_more_data,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Split complete -> train={totals['train']}, val={totals['val']}, test={totals['test']}, total={totals['total']}")
    print(f"OOD negative -> {report['ood_negative']}")
    print(f"Classes below 300-image target: {len(need_more_data)} / {len(ECOSCRAP_CLASSES)}")
    print(f"Wrote {MANIFEST_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
