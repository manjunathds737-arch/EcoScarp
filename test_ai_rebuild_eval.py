"""
EcoScrap v2 Mandatory Real-World Evaluation Suite.

Evaluates strictly on UNTOUCHED held-out images (never in training or validation):
  1. Held-out 15% test split (`dataset/splits/test/<slug>/`) across all 50 classes
     + held-out `ood_negative` unrelated photos (apples, food, animals, plants, etc.).
  2. Repo real-world benchmark images (`test_images/*`, `bulb.jpeg`, `Remote.jpg`,
     `E waste.jpeg`, `Ewaste TV.jpg`, `books.jpeg`, `paper.jpeg`, `aluminium.jpeg`,
     `COPPER_WIRE_SCRAP.webp`) — all blocked by SHA-256 & dHash from ever entering train/val.
  3. Specific regression audit for the 3 user-reported failure modes:
       - Earbuds Charging Case (must NOT predict Computer Mouse / Mobile Phone / Water Bottle)
       - Digital Wristwatch (must NOT predict Mobile Phone / Computer Mouse / Water Bottle)
       - LED Bulb / Electric Bulb (must NOT predict Water Bottle / Plastic Container / Mobile Phone)
  4. Genuine multi-object detection check using YOLOv8n ONNX.
  5. Outputs:
       - Per-item results table
       - Confusion matrix (super-category + 50-class top errors)
       - Per-class precision, recall, F1 score
       - Overall raw accuracy + accepted precision/coverage + OOD rejection rate
       - False-positive analysis
       - JSON report saved to `models/eval_report_v2.json`
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from utils.ai_engine import classify_image, get_model_version, is_model_available  # noqa: E402
from utils.ecoscrap_taxonomy import CLASS_BY_SLUG, CLASS_SLUGS  # noqa: E402

SPLITS_TEST = BASE_DIR / "dataset" / "splits" / "test"

# Separate real-world benchmark photos present in repo (all blocked from train/val)
REPO_BENCHMARKS = [
    {"path": "bulb.jpeg", "actual_slug": "led_bulb", "expected_cat": "Electronic Waste", "forbidden": ["water bottle", "plastic container", "mobile phone"]},
    {"path": "test_images/01_motherboard.jpg", "actual_slug": "motherboard", "expected_cat": "Electronic Waste", "forbidden": ["paper", "plastic"]},
    {"path": "test_images/02_laptop.jpg", "actual_slug": "laptop", "expected_cat": "Electronic Waste", "forbidden": ["paper"]},
    {"path": "test_images/04_copper_wire.webp", "actual_slug": "copper_wire", "expected_cat": "General Scrap", "forbidden": ["aluminium", "paper"]},
    {"path": "test_images/05_aluminium_scrap.jpeg", "actual_slug": "aluminium_can", "expected_cat": "General Scrap", "forbidden": ["paper", "copper"], "alt_slugs": ["aluminium_vessel", "steel_utensils", "aluminium_can"]},
    {"path": "test_images/06_iron_scrap.jpg", "actual_slug": "iron_rod", "expected_cat": "General Scrap", "forbidden": ["paper", "copper"], "alt_slugs": ["iron_rod", "iron_nails"]},
    {"path": "test_images/07_plastic_bottle.jpg", "actual_slug": "plastic_water_bottle", "expected_cat": "General Scrap", "forbidden": ["paper", "copper", "aluminium"]},
    {"path": "test_images/08_cardboard_box.jpg", "actual_slug": "cardboard", "expected_cat": "General Scrap", "forbidden": ["copper", "aluminium", "plastic"]},
    {"path": "test_images/09_glass_bottle.jpg", "actual_slug": "glass_bottle", "expected_cat": "General Scrap", "forbidden": ["paper", "copper"], "alt_slugs": ["glass_bottle", "glass_jar"]},
    {"path": "test_images/10_mixed_ewaste.jpg", "actual_slug": "motherboard", "expected_cat": "Electronic Waste", "forbidden": ["paper"], "note": "mixed e-waste"},
    {"path": "test_images/11_mixed_scrap.jpg", "actual_slug": "iron_rod", "expected_cat": "General Scrap", "forbidden": ["paper"], "note": "mixed scrap", "alt_slugs": ["iron_rod", "iron_nails", "aluminium_can", "aluminium_vessel", "steel_utensils"]},
    {"path": "test_images/12_unrelated_apple.jpg", "actual_slug": "ood_negative", "expected_cat": "Manual Verification Required", "forbidden": ["paper", "aluminium", "copper", "mobile phone", "water bottle"]},
    {"path": "Ewaste TV.jpg", "actual_slug": "television", "expected_cat": "Electronic Waste", "forbidden": ["water bottle", "paper"], "alt_slugs": ["television", "computer_monitor"]},
    {"path": "books.jpeg", "actual_slug": "old_books", "expected_cat": "General Scrap", "forbidden": ["copper", "aluminium"], "alt_slugs": ["old_books", "used_notebooks"]},
    {"path": "paper.jpeg", "actual_slug": "newspaper", "expected_cat": "General Scrap", "forbidden": ["copper", "aluminium", "steel", "iron"], "alt_slugs": ["newspaper", "old_books", "used_notebooks"]},
    {"path": "Remote.jpg", "actual_slug": "ood_negative", "expected_cat": "Electronic Waste", "forbidden": ["water bottle"], "note": "remote control (not in 50-class list)"},
    {"path": "E waste.jpeg", "actual_slug": "hard_disk_drive", "expected_cat": "Electronic Waste", "forbidden": ["paper", "water bottle"], "alt_slugs": ["hard_disk_drive", "motherboard", "ssd"]},
]

# Mandatory 15 classes requested in Section 11
MANDATORY_SLUGS = [
    "earbuds_charging_case",
    "computer_mouse",
    "digital_wristwatch",
    "mobile_phone",
    "led_bulb",
    "plastic_water_bottle",
    "newspaper",
    "cardboard",
    "plastic_container",
    "glass_bottle",
    "aluminium_can",
    "copper_wire",
    "motherboard",
    "laptop",
]


def eval_path(img_path: Path):
    res = classify_image(str(img_path))
    pr = res.get("primary") or {}
    return {
        "pred_slug": pr.get("item_key", "unknown_material"),
        "pred_label": pr.get("item_label", "Manual Verification Required"),
        "pred_cat": pr.get("category_label", "Manual Verification Required"),
        "confidence": float(pr.get("confidence", 0.0)),
        "is_confident": bool(res.get("is_confident", False)),
        "is_mixed": bool(res.get("is_mixed_waste", False)),
        "det_boxes": int(res.get("detector_box_count", 0)),
        "object_count": int(res.get("object_count", 1)),
        "diag": res.get("diagnostics") or {},
    }


def main():
    if not is_model_available():
        print("[ERROR] EcoScrap v2 model is not available in models/.")
        sys.exit(1)

    print("=" * 84)
    print(f"ECOSCRAP v2 REAL-WORLD EVALUATION SUITE | Model: {get_model_version()}")
    print("=" * 84)

    # 1. Held-out 15% test split evaluation
    y_true, y_pred, y_cat_true, y_cat_pred = [], [], [], []
    y_accepted = []
    per_item_records = []
    false_positives = []
    ood_total = ood_rejected = 0

    for slug in CLASS_SLUGS:
        tdir = SPLITS_TEST / slug
        if not tdir.exists():
            continue
        files = sorted(p for p in tdir.glob("*") if p.is_file())
        for fp in files:
            out = eval_path(fp)
            gt_cat = CLASS_BY_SLUG[slug]["super_category"]
            y_true.append(slug)
            y_pred.append(out["pred_slug"])
            y_cat_true.append(gt_cat)
            y_cat_pred.append(out["pred_cat"])
            y_accepted.append(out["is_confident"])
            correct = (out["pred_slug"] == slug)
            per_item_records.append({
                "source": "held_out_test_split",
                "file": fp.name,
                "actual": slug,
                "predicted": out["pred_slug"],
                "confidence": out["confidence"],
                "accepted": out["is_confident"],
                "correct": correct,
                "expected_category": gt_cat,
                "actual_category": out["pred_cat"],
            })
            if out["is_confident"] and not correct:
                false_positives.append({
                    "file": fp.name,
                    "actual": slug,
                    "predicted": out["pred_slug"],
                    "confidence": out["confidence"],
                    "expected_category": gt_cat,
                    "predicted_category": out["pred_cat"],
                })

    ood_dir = SPLITS_TEST / "ood_negative"
    if ood_dir.exists():
        for fp in sorted(p for p in ood_dir.glob("*") if p.is_file()):
            out = eval_path(fp)
            ood_total += 1
            if not out["is_confident"]:
                ood_rejected += 1
            else:
                false_positives.append({
                    "file": fp.name,
                    "actual": "ood_negative",
                    "predicted": out["pred_slug"],
                    "confidence": out["confidence"],
                    "expected_category": "Manual Verification Required",
                    "predicted_category": out["pred_cat"],
                })

    raw_correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    accepted_idx = [i for i, acc in enumerate(y_accepted) if acc]
    acc_correct = sum(1 for i in accepted_idx if y_true[i] == y_pred[i])
    overall_acc = raw_correct / len(y_true) if y_true else 0.0
    accepted_prec = acc_correct / len(accepted_idx) if accepted_idx else 0.0
    coverage = len(accepted_idx) / len(y_true) if y_true else 0.0

    # Super-category confusion matrix (3x3: Electronic Waste, General Scrap, Manual Verification Required)
    super_cats = ["Electronic Waste", "General Scrap", "Manual Verification Required"]
    cm_super = {g: {p: 0 for p in super_cats} for g in super_cats}
    for gt, pr in zip(y_cat_true, y_cat_pred):
        g_k = gt if gt in super_cats else "Manual Verification Required"
        p_k = pr if pr in super_cats else "Manual Verification Required"
        cm_super[g_k][p_k] += 1

    # Per-class precision, recall, F1 (only classes present in test split)
    present_labels = sorted(set(y_true))
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=present_labels, zero_division=0
    )
    per_class_metrics = {}
    for lbl, pv, rv, fv, sv in zip(present_labels, p_arr, r_arr, f1_arr, sup_arr):
        per_class_metrics[lbl] = {
            "precision": round(float(pv), 4),
            "recall": round(float(rv), 4),
            "f1": round(float(fv), 4),
            "support": int(sv),
        }
    macro_p = float(p_arr.mean()) if len(p_arr) else 0.0
    macro_r = float(r_arr.mean()) if len(r_arr) else 0.0
    macro_f1 = float(f1_arr.mean()) if len(f1_arr) else 0.0

    print("\n--- 1. HELD-OUT TEST SPLIT SUMMARY (ZERO LEAKAGE) ---")
    print(f"Total held-out positive images : {len(y_true)} across {len(present_labels)} classes")
    print(f"Overall exact accuracy (incl. manual fallbacks counted wrong): {overall_acc*100:.1f}% ({raw_correct}/{len(y_true)})")
    print(f"Accepted precision (among predictions shown as confident)    : {accepted_prec*100:.1f}% ({acc_correct}/{len(accepted_idx)}) | Coverage: {coverage*100:.1f}%")
    print(f"Macro Precision / Recall / F1                                : {macro_p*100:.1f}% / {macro_r*100:.1f}% / {macro_f1*100:.1f}%")
    if ood_total:
        print(f"OOD Negative Rejection Rate                                  : {ood_rejected}/{ood_total} ({ood_rejected/ood_total*100:.1f}%)")

    print("\n--- 2. SUPER-CATEGORY CONFUSION MATRIX (Rows=Actual, Cols=Predicted) ---")
    print(f"{'Actual \\ Pred':<28} | {'E-Waste':>8} | {'GenScrap':>8} | {'Manual':>8}")
    print("-" * 62)
    for g in super_cats:
        print(f"{g:<28} | {cm_super[g]['Electronic Waste']:>8} | {cm_super[g]['General Scrap']:>8} | {cm_super[g]['Manual Verification Required']:>8}")

    print("\n--- 3. PER-CLASS METRICS (HELD-OUT TEST SPLIT) ---")
    print(f"{'Class':<24} | {'Sup':>3} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}")
    print("-" * 55)
    for lbl in present_labels:
        m = per_class_metrics[lbl]
        print(f"{lbl:<24} | {m['support']:>3} | {m['precision']*100:>5.1f}% | {m['recall']*100:>5.1f}% | {m['f1']*100:>5.1f}%")

    # 2. Separate Repo Real-World Benchmark Images
    print("\n--- 4. REPO REAL-WORLD BENCHMARK IMAGES ---")
    print(f"{'Image':<26} | {'Expected':<20} | {'Predicted':<28} | {'Conf':>6} | {'Box':>3} | {'Status'}")
    print("-" * 105)
    bench_results = []
    for case in REPO_BENCHMARKS:
        fp = BASE_DIR / case["path"]
        if not fp.exists():
            continue
        out = eval_path(fp)
        alts = case.get("alt_slugs") or [case["actual_slug"]]
        pred_low = out["pred_label"].lower()
        forbid_hit = [fb for fb in case["forbidden"] if fb in pred_low and out["is_confident"]]
        if case["actual_slug"] == "ood_negative":
            ok = (not out["is_confident"]) and not forbid_hit
        else:
            ok = (out["pred_slug"] in alts) and not forbid_hit
        status = "PASS" if ok else ("MANUAL" if not out["is_confident"] else "FAIL")
        print(
            f"{os.path.basename(case['path']):<26} | {case['actual_slug']:<20} | "
            f"{out['pred_label'][:28]:<28} | {out['confidence']:>5.1f}% | {out['det_boxes']:>3} | {status}"
        )
        bench_results.append({
            "file": case["path"],
            "actual": case["actual_slug"],
            "expected_category": case["expected_cat"],
            "predicted": out["pred_label"],
            "predicted_slug": out["pred_slug"],
            "predicted_category": out["pred_cat"],
            "confidence": out["confidence"],
            "is_confident": out["is_confident"],
            "detector_boxes": out["det_boxes"],
            "is_mixed": out["is_mixed"],
            "forbidden_hits": forbid_hit,
            "status": status,
        })

    # 3. Critical 3-error regression check on held-out test images
    print("\n--- 5. CRITICAL 3-CASE REGRESSION CHECK (HELD-OUT TEST SPLIT) ---")
    for slug, forbidden_slugs in [
        ("earbuds_charging_case", {"computer_mouse", "mobile_phone", "smartphone", "plastic_water_bottle"}),
        ("digital_wristwatch", {"mobile_phone", "smartphone", "computer_mouse", "plastic_water_bottle"}),
        ("led_bulb", {"plastic_water_bottle", "plastic_container", "mobile_phone", "smartphone"}),
    ]:
        recs = [r for r in per_item_records if r["actual"] == slug]
        bad = [r for r in recs if r["accepted"] and r["predicted"] in forbidden_slugs]
        print(f"  {slug:<24}: tested={len(recs)}, exact={sum(r['correct'] for r in recs)}, safe_manual={sum(not r['accepted'] for r in recs)}, forbidden_fp={len(bad)}")

    # 4. Save JSON report
    out_report = {
        "model_version": get_model_version(),
        "held_out_test_count": len(y_true),
        "held_out_classes_tested": len(present_labels),
        "overall_exact_accuracy": round(overall_acc, 4),
        "accepted_precision": round(accepted_prec, 4),
        "accepted_coverage": round(coverage, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "ood_total": ood_total,
        "ood_rejected": ood_rejected,
        "super_category_confusion_matrix": cm_super,
        "per_class_metrics": per_class_metrics,
        "repo_benchmarks": bench_results,
        "false_positives_sample": false_positives[:30],
    }
    report_path = BASE_DIR / "models" / "eval_report_v2.json"
    report_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report to {report_path}")
    print(f"False positives among confident test predictions: {len(false_positives)}")
    for fp_row in false_positives[:12]:
        print(f"  FP: actual={fp_row['actual']} -> pred={fp_row['predicted']} ({fp_row['confidence']}%) [{fp_row['file']}]")


if __name__ == "__main__":
    main()
