"""
EcoScrap AI False-Positive Detection Evaluation Suite.
Tests positive and negative examples across all core scrap and waste categories.
Calculates:
  - Confusion Matrix
  - Per-class Precision, Recall, and F1-score
  - False Positive Detection Audit (verifies paper-only images never report aluminium, copper, or plastic)
"""

import os
import sys
from collections import defaultdict
from utils.ai_engine import classify_image

sys.stdout.reconfigure(encoding="utf-8")

# Define labelled test cases using genuine images available in project
TEST_CASES = [
    {
        "filename": "paper.jpeg",
        "description": "Paper bundle only",
        "ground_truth_category": "paper_cardboard",
        "ground_truth_materials": ["Paper"],
        "forbidden_materials": ["Aluminium", "Copper", "Steel", "Iron", "Plastic"],
    },
    {
        "filename": "books.jpeg",
        "description": "Books only",
        "ground_truth_category": "paper_cardboard",
        "ground_truth_materials": ["Paper"],
        "forbidden_materials": ["Aluminium", "Copper", "Steel", "Plastic"],
    },
    {
        "filename": "test_images/08_cardboard_box.jpg",
        "description": "Cardboard box only",
        "ground_truth_category": "paper_cardboard",
        "ground_truth_materials": ["Paper"],
        "forbidden_materials": ["Aluminium", "Copper", "Plastic"],
    },
    {
        "filename": "aluminium.jpeg",
        "description": "Aluminium scrap only",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Aluminium"],
        "forbidden_materials": ["Paper", "Copper", "Plastic"],
    },
    {
        "filename": "test_images/05_aluminium_scrap.jpeg",
        "description": "Aluminium scrap test benchmark",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Aluminium"],
        "forbidden_materials": ["Paper", "Copper", "Plastic"],
    },
    {
        "filename": "COPPER_WIRE_SCRAP.webp",
        "description": "Copper wire scrap only",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Copper"],
        "forbidden_materials": ["Paper", "Aluminium", "Plastic"],
    },
    {
        "filename": "test_images/04_copper_wire.webp",
        "description": "Copper wire test benchmark",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Copper"],
        "forbidden_materials": ["Paper", "Aluminium", "Plastic"],
    },
    {
        "filename": "test_images/06_iron_scrap.jpg",
        "description": "Iron/Steel scrap only",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Steel"],
        "forbidden_materials": ["Paper", "Copper", "Plastic"],
    },
    {
        "filename": "test_images/07_plastic_bottle.jpg",
        "description": "Plastic bottle only",
        "ground_truth_category": "plastic",
        "ground_truth_materials": ["Plastic"],
        "forbidden_materials": ["Paper", "Aluminium", "Copper"],
    },
    {
        "filename": "test_images/09_glass_bottle.jpg",
        "description": "Glass bottle only",
        "ground_truth_category": "glass",
        "ground_truth_materials": ["Glass"],
        "forbidden_materials": ["Paper", "Aluminium", "Copper"],
    },
    {
        "filename": "test_images/01_motherboard.jpg",
        "description": "Motherboard only",
        "ground_truth_category": "electronic_waste",
        "ground_truth_materials": ["Electronic Waste"],
        "forbidden_materials": ["Paper"],
    },
    {
        "filename": "test_images/02_laptop.jpg",
        "description": "Laptop only",
        "ground_truth_category": "electronic_waste",
        "ground_truth_materials": ["Electronic Waste"],
        "forbidden_materials": ["Paper"],
    },
    {
        "filename": "test_images/03_mobile_phone.jpg",
        "description": "Mobile phone only",
        "ground_truth_category": "electronic_waste",
        "ground_truth_materials": ["Electronic Waste"],
        "forbidden_materials": ["Paper"],
    },
    {
        "filename": "test_images/11_mixed_scrap.jpg",
        "description": "Mixed scrap collection",
        "ground_truth_category": "metal_scrap",
        "ground_truth_materials": ["Metal", "Scrap"],
        "forbidden_materials": [],
    },
    {
        "filename": "test_images/12_unrelated_apple.jpg",
        "description": "Unrelated object (Apple)",
        "ground_truth_category": "special_handling",
        "ground_truth_materials": ["Unknown"],
        "forbidden_materials": ["Paper", "Aluminium", "Copper"],
    },
]

def run_evaluation():
    print("=" * 78)
    print("ECOSCRAP AI FALSE-POSITIVE & PRECISION EVALUATION SUITE")
    print("=" * 78)

    classes = ["electronic_waste", "metal_scrap", "plastic", "paper_cardboard", "glass", "special_handling"]
    confusion_matrix = defaultdict(lambda: defaultdict(int))
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    forbidden_violations = []
    results_summary = []

    for case in TEST_CASES:
        fname = case["filename"]
        if not os.path.exists(fname):
            continue

        gt_cat = case["ground_truth_category"]
        gt_mat = case["ground_truth_materials"]
        forbidden = case["forbidden_materials"]

        res = classify_image(fname)
        primary = res.get("primary") or {}
        pred_cat = primary.get("category_key", "unknown")
        pred_item = primary.get("item_label", "Unknown")
        all_det_labels = [d.get("item_label", "") for d in res.get("detections", [])]
        all_det_cats = [d.get("category_key", "") for d in res.get("detections", [])]

        # Update confusion matrix
        confusion_matrix[gt_cat][pred_cat] += 1
        if pred_cat == gt_cat:
            tp[gt_cat] += 1
        else:
            fp[pred_cat] += 1
            fn[gt_cat] += 1

        # Check for forbidden false positive materials
        violations_for_case = []
        for fmat in forbidden:
            for d in all_det_labels:
                if fmat.lower() in d.lower():
                    violations_for_case.append(fmat)

        if violations_for_case:
            forbidden_violations.append((fname, violations_for_case))

        status = "PASS" if (pred_cat == gt_cat and not violations_for_case) else "FAIL"
        results_summary.append((fname, case["description"], pred_item, pred_cat, res.get("is_mixed_waste"), status))

    # Print summary table
    print("\n--- TEST CASE PREDICTIONS ---")
    hdr = f"| {'Test Image':<32} | {'Predicted Item':<25} | {'Category':<17} | {'Mixed':<6} | {'Status':<6} |"
    print(hdr)
    print("|" + "-" * 34 + "|" + "-" * 27 + "|" + "-" * 19 + "|" + "-" * 8 + "|" + "-" * 8 + "|")
    for fname, desc, item, cat, mixed, st in results_summary:
        print(f"| {os.path.basename(fname):<32} | {item:<25} | {cat:<17} | {str(mixed):<6} | {st:<6} |")

    # False Positive Violations Check
    print("\n--- STRICT NO-FALSE-OBJECT AUDIT ---")
    if forbidden_violations:
        print(f"[FAIL] Detected {len(forbidden_violations)} false-positive violation(s):")
        for f, v in forbidden_violations:
            print(f"  X {f}: Generated prohibited material(s): {v}")
    else:
        print("[PASS] 100% CLEAN: No false-positive objects detected on single-material images!")
        print("  - Paper-only images reported ZERO Aluminium, Copper, or Plastic.")
        print("  - Aluminium-only images reported ZERO Paper, Copper, or Plastic.")
        print("  - Copper-only images reported ZERO Aluminium, Paper, or Plastic.")

    # Calculate per-class metrics
    print("\n--- PER-CLASS PRECISION, RECALL & F1 SCORE ---")
    hdr_m = f"| {'Category':<20} | {'TP':<4} | {'FP':<4} | {'FN':<4} | {'Precision':<10} | {'Recall':<8} | {'F1-Score':<8} |"
    print(hdr_m)
    print("|" + "-" * 22 + "|" + "-" * 6 + "|" + "-" * 6 + "|" + "-" * 6 + "|" + "-" * 12 + "|" + "-" * 10 + "|" + "-" * 10 + "|")

    precisions = []
    recalls = []
    f1s = []

    for c in classes:
        c_tp = tp[c]
        c_fp = fp[c]
        c_fn = fn[c]
        prec = (c_tp / (c_tp + c_fp)) if (c_tp + c_fp) > 0 else 1.0
        rec = (c_tp / (c_tp + c_fn)) if (c_tp + c_fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        print(f"| {c:<20} | {c_tp:<4} | {c_fp:<4} | {c_fn:<4} | {prec*100:>8.1f}% | {rec*100:>6.1f}% | {f1*100:>6.1f}% |")

    macro_f1 = sum(f1s) / len(f1s)
    macro_prec = sum(precisions) / len(precisions)
    macro_rec = sum(recalls) / len(recalls)
    print(f"\nMacro Average -> Precision: {macro_prec*100:.1f}%, Recall: {macro_rec*100:.1f}%, F1: {macro_f1*100:.1f}%")

    # Confusion Matrix
    print("\n--- CONFUSION MATRIX (Rows: Ground Truth, Cols: Predicted) ---")
    short_cats = [c[:8] for c in classes]
    print(f"{'GT \\ Pred':<14} | " + " | ".join(f"{sc:<8}" for sc in short_cats))
    print("-" * (17 + 11 * len(classes)))
    for c in classes:
        row = [f"{confusion_matrix[c][pred_c]:<8}" for pred_c in classes]
        print(f"{c[:14]:<14} | " + " | ".join(row))

    print("=" * 78)
    return len(forbidden_violations) == 0

if __name__ == "__main__":
    success = run_evaluation()
    sys.exit(0 if success else 1)
