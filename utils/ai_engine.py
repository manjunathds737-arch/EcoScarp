"""
EcoScrap Precision AI Engine — Exact 50-Material SigLIP Hybrid ONNX Pipeline.

Strict UI/UX Preservation:
  - Preserves 100% of existing public symbols, constants, TAXONOMY, RECYCLING_DECISIONS,
    and classify_image() JSON return schema. Zero HTML/CSS/JS/route/translation changes.

Core Accuracy Upgrades (Backend Only):
  1. Replaces ImageNet-1000 keyword hacks & 8-class WasteWise fallback with a dedicated
     50-material classifier aligned 1:1 with MySQL `item_types` (23 E-Waste + 27 General Scrap).
  2. Uses quantized SigLIP Base-16-224 vision encoder (`models/ecoscrap_vision_uint8.onnx`)
     with 2-pass Test-Time Augmentation (original + horizontal flip L2-averaged embedding)
     and a trained hybrid head (`models/ecoscrap_50_head.npz`): multi-prompt text prototypes
     + visual class centroids + class-balanced regularized Logistic Regression probe.
  3. Zero hardcoded image-specific rules and zero fake 72%/75%/82% confidence inflation.
  4. Sibling-aware margin validation + OOD negative-prompt rejection + blank/blurry filter:
     unclear or unrelated images return the existing `unknown_material` response so the
     existing UI card asks the user for manual selection instead of guessing wrong.
  5. Removes fake 3x3 saliency-grid crops that produced phantom mixed-waste cards.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from utils.ecoscrap_50_taxonomy import MAT_BY_SLUG, MAT_SLUGS, MATERIALS_50

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
VISION_ONNX_PATH = MODELS_DIR / "ecoscrap_vision_uint8.onnx"
HEAD_NPZ_PATH = MODELS_DIR / "ecoscrap_50_head.npz"

# ---------------------------------------------------------------------------
# 8 Official Handling Categories (Backward-Compatible Constants)
# ---------------------------------------------------------------------------
HANDLING_REUSABLE = "Reusable"
HANDLING_REPAIRABLE = "Repairable"
HANDLING_EWASTE = "Electronic Waste"
HANDLING_RECYCLABLE_SCRAP = "Recyclable Scrap"
HANDLING_RECOVERABLE = "Recoverable Material"
HANDLING_NON_RECYCLABLE = "Non-Recyclable Waste"
HANDLING_SPECIAL = "Special Handling Required"
HANDLING_UNKNOWN = "Unknown / Needs Manual Verification"

RECYCLING_DECISIONS = {
    HANDLING_REUSABLE: {"label": "Reusable", "description": "Item can be cleaned, refurbished, or directly reused."},
    HANDLING_REPAIRABLE: {"label": "Repairable", "description": "Item requires servicing or minor parts replacement before reuse."},
    HANDLING_EWASTE: {"label": "Electronic Waste", "description": "E-waste requiring certified demanufacturing and component recovery."},
    HANDLING_RECYCLABLE_SCRAP: {"label": "Recyclable Scrap", "description": "Material suited for direct smelting, shredding, or repulping."},
    HANDLING_RECOVERABLE: {"label": "Recoverable Material", "description": "Commodity metals or polymers extractable via industrial recycling."},
    HANDLING_NON_RECYCLABLE: {"label": "Non-Recyclable Waste", "description": "Residual non-recyclable solid waste for safe containment."},
    HANDLING_SPECIAL: {"label": "Special Handling Required", "description": "Requires careful handling or certified recycling."},
    HANDLING_UNKNOWN: {"label": "Unknown / Needs Manual Verification", "description": "Visual features inconclusive. Please upload a clearer photo or select manually."},
}

CONFIDENCE_THRESHOLD = 35.0


def _build_taxonomy() -> dict:
    cats = {
        "electronic_waste": {
            "label": "Electronic Waste",
            "icon": "bi-cpu-fill",
            "color": "#ef4444",
            "badge_class": "bg-danger",
            "recycling_class": "Electronic Waste",
            "handling_category": HANDLING_EWASTE,
            "is_ewaste": True,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"ewaste_items": {"label": "Electronic Waste", "items": {}}},
        },
        "metal_scrap": {
            "label": "Metal Scrap",
            "icon": "bi-gear-fill",
            "color": "#f59e0b",
            "badge_class": "bg-warning text-dark",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECOVERABLE,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"metal_items": {"label": "Metal Scrap", "items": {}}},
        },
        "plastic": {
            "label": "Plastic",
            "icon": "bi-droplet-fill",
            "color": "#3b82f6",
            "badge_class": "bg-primary",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"plastic_items": {"label": "Plastic", "items": {}}},
        },
        "paper_cardboard": {
            "label": "Paper & Cardboard",
            "icon": "bi-newspaper",
            "color": "#8b5cf6",
            "badge_class": "bg-info text-dark",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"paper_items": {"label": "Paper & Cardboard", "items": {}}},
        },
        "glass": {
            "label": "Glass",
            "icon": "bi-cup-straw",
            "color": "#06b6d4",
            "badge_class": "bg-info",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"glass_items": {"label": "Glass", "items": {}}},
        },
        "other_materials": {
            "label": "Rubber, Textiles & Wood",
            "icon": "bi-boxes",
            "color": "#64748b",
            "badge_class": "bg-secondary",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"other_items": {"label": "Rubber & Other Scrap", "items": {}}},
        },
        "special_handling": {
            "label": "Special Handling / Hazardous",
            "icon": "bi-exclamation-triangle-fill",
            "color": "#dc2626",
            "badge_class": "bg-danger",
            "recycling_class": HANDLING_UNKNOWN,
            "handling_category": HANDLING_UNKNOWN,
            "is_ewaste": False,
            "is_recyclable": False,
            "is_scrap": False,
            "subcategories": {
                "hazardous_items": {
                    "label": "Unidentified / Manual Check",
                    "items": {
                        "unknown_material": {
                            "label": "Unidentified Object",
                            "material": "Unknown visual composition",
                            "is_reusable": False,
                            "handling_category": HANDLING_UNKNOWN,
                            "action": "Image unclear or outside supported categories. Please upload a clearer photo or select the item manually.",
                            "db_item_name": "",
                        }
                    },
                }
            },
        },
    }
    sub_map = {
        "electronic_waste": "ewaste_items",
        "metal_scrap": "metal_items",
        "plastic": "plastic_items",
        "paper_cardboard": "paper_items",
        "glass": "glass_items",
        "other_materials": "other_items",
    }
    for m in MATERIALS_50:
        ck = m["taxonomy_cat"]
        sk = sub_map[ck]
        cats[ck]["subcategories"][sk]["items"][m["slug"]] = {
            "label": m["item_name"],
            "material": m["material"],
            "is_reusable": False,
            "handling_category": HANDLING_EWASTE if m["is_ewaste"] else HANDLING_RECYCLABLE_SCRAP,
            "action": m["action"],
            "db_item_name": m["item_name"],
        }
    return cats


TAXONOMY = _build_taxonomy()

# ---------------------------------------------------------------------------
# Lazy Thread-Safe ONNX Runtime Singleton (Memory-frugal for Render 512 MB)
# ---------------------------------------------------------------------------
_vision_sess = None
_head_state: dict | None = None
_loaded = False
_LOCK = threading.Lock()


def _l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.maximum(np.sum(e), 1e-12)


def _get_engine():
    global _vision_sess, _head_state, _loaded
    if _loaded:
        return _vision_sess, _head_state
    with _LOCK:
        if _loaded:
            return _vision_sess, _head_state
        _loaded = True
        if not (VISION_ONNX_PATH.exists() and HEAD_NPZ_PATH.exists()):
            logger.error("50-material EcoScrap model files missing in %s", MODELS_DIR)
            return None, None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = False
            low_ram = bool(os.getenv("RENDER") or os.getenv("LOW_RAM_MODE"))
            opts.intra_op_num_threads = 1 if low_ram else 2
            opts.inter_op_num_threads = 1

            _vision_sess = ort.InferenceSession(str(VISION_ONNX_PATH), opts, providers=["CPUExecutionProvider"])
            d = np.load(str(HEAD_NPZ_PATH), allow_pickle=False)
            slugs = [str(s) for s in d["slugs"]]
            sibs = [str(s) for s in d["sib_groups"]]
            n = len(slugs)
            same_sib = np.zeros((n, n), dtype=bool)
            for i in range(n):
                for j in range(n):
                    same_sib[i, j] = (sibs[i] == sibs[j])

            _head_state = {
                "model_version": str(d["model_version"][0]),
                "slugs": slugs,
                "same_sib": same_sib,
                "text_pos": d["text_pos"].astype(np.float32),
                "text_ood": d["text_ood"].astype(np.float32),
                "proto_vis": d["proto_vis"].astype(np.float32),
                "W": d["W"].astype(np.float32),
                "b": d["b"].astype(np.float32),
                "has_cls": d["has_cls"].astype(bool),
                "w_zs": float(d["w_zs"][0]),
                "w_vp": float(d["w_vp"][0]),
                "w_pr": float(d["w_pr"][0]),
                "zs_scale": float(d["zs_scale"][0]),
                "min_zs_sim": float(d["min_zs_sim"][0]),
                "min_ood_gap": float(d["min_ood_gap"][0]),
                "min_prob": float(d["min_prob"][0]),
                "min_ns_margin": float(d["min_ns_margin"][0]),
                "in_name": _vision_sess.get_inputs()[0].name,
            }
            logger.info("Loaded EcoScrap 50-material engine: %s", _head_state["model_version"])
        except Exception as exc:
            logger.exception("Failed to load EcoScrap 50-material engine: %s", exc)
            _vision_sess = None
            _head_state = None
    return _vision_sess, _head_state


def is_model_available() -> bool:
    vs, st = _get_engine()
    return vs is not None and st is not None


def _preprocess_siglip(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def _embed_tta(img: Image.Image, vs, in_name: str, use_tta: bool = True) -> np.ndarray:
    """Extract L2-normalized embedding using 2-pass TTA (original + horizontal flip)."""
    e1 = vs.run(["pooler_output"], {in_name: _preprocess_siglip(img)})[0][0].astype(np.float32)
    if not use_tta:
        return _l2_norm(e1)
    flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    e2 = vs.run(["pooler_output"], {in_name: _preprocess_siglip(flipped)})[0][0].astype(np.float32)
    return _l2_norm(_l2_norm(e1) + _l2_norm(e2))


def _image_quality_stats(img: Image.Image) -> tuple[float, float]:
    small = img.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    arr_g = np.asarray(small, dtype=np.float32)
    edges = np.asarray(small.filter(ImageFilter.FIND_EDGES), dtype=np.uint8)
    edge_density = float(np.mean(edges > 30))
    lap = np.abs(
        arr_g[1:-1, 1:-1] * 4
        - arr_g[:-2, 1:-1]
        - arr_g[2:, 1:-1]
        - arr_g[1:-1, :-2]
        - arr_g[1:-1, 2:]
    )
    return float(np.var(lap)), edge_density


def _crop_to_base64_jpeg(crop_img: Image.Image, max_dim: int = 180) -> str:
    crop_copy = crop_img.copy()
    crop_copy.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop_copy.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_detection(mat: dict | None, score: float, crop_b64: str, raw_label: str = "") -> dict:
    if mat is None:
        cat = TAXONOMY["special_handling"]
        return {
            "item_key": "unknown_material",
            "item_label": "Unidentified Object",
            "object_name": "Unidentified Object",
            "material": "Unknown visual composition",
            "is_ewaste": False,
            "is_recyclable": False,
            "is_reusable": False,
            "is_scrap": False,
            "handling_category": HANDLING_UNKNOWN,
            "recommended_action": "Unable to identify this material confidently. Please upload a clearer photo or select the category manually.",
            "level_1_category": cat["label"],
            "level_2_subcategory": "Unidentified",
            "level_3_item": "Unidentified Object",
            "level_4_material": "Unknown visual composition",
            "level_5_recycling_class": HANDLING_UNKNOWN,
            "level_6_recommended_action": "Unable to identify this material confidently. Please upload a clearer photo or select the category manually.",
            "category_key": "special_handling",
            "category_label": cat["label"],
            "subcategory_label": "Unidentified",
            "confidence": float(round(max(0.0, min(100.0, score)), 1)),
            "icon": cat["icon"],
            "color": cat["color"],
            "badge_class": cat["badge_class"],
            "region_name": "Full Photograph",
            "crop_image": crop_b64,
            "raw_label": raw_label,
            "db_item_name": "",
            "recycling_classification": HANDLING_UNKNOWN,
            "is_confident": False,
        }

    ck = mat["taxonomy_cat"]
    cat = TAXONOMY[ck]
    handling = HANDLING_EWASTE if mat["is_ewaste"] else HANDLING_RECYCLABLE_SCRAP
    return {
        "item_key": mat["slug"],
        "item_label": mat["item_name"],
        "object_name": mat["item_name"],
        "material": mat["material"],
        "is_ewaste": mat["is_ewaste"],
        "is_recyclable": mat["is_recyclable"],
        "is_reusable": False,
        "is_scrap": True,
        "handling_category": handling,
        "recommended_action": mat["action"],
        "level_1_category": cat["label"],
        "level_2_subcategory": mat["db_cat"],
        "level_3_item": mat["item_name"],
        "level_4_material": mat["material"],
        "level_5_recycling_class": handling,
        "level_6_recommended_action": mat["action"],
        "category_key": ck,
        "category_label": cat["label"],
        "subcategory_label": mat["db_cat"],
        "confidence": float(round(max(0.0, min(100.0, score)), 1)),
        "icon": cat["icon"],
        "color": cat["color"],
        "badge_class": cat["badge_class"],
        "region_name": "Primary Object",
        "crop_image": crop_b64,
        "raw_label": raw_label or mat["slug"],
        "db_item_name": mat["item_name"],
        "recycling_classification": handling,
        "is_confident": True,
    }


def _classify_with_gemini(orig_img: Image.Image) -> dict | None:
    """Optional Tier-0 multimodal classifier when operator sets GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            from config import Config as _Cfg
            api_key = getattr(_Cfg, "GEMINI_API_KEY", "").strip()
        except Exception:
            api_key = ""
    if not api_key:
        return None

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash"
    try:
        work = orig_img.copy()
        work.thumbnail((768, 768), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        work.save(buf, format="JPEG", quality=82)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
        names = [m["item_name"] for m in MATERIALS_50]
        prompt = (
            "Identify the primary object strictly as one of these 50 EcoScrap catalog names, "
            f"or 'UNKNOWN' if unclear/unrelated: [{', '.join(names)}]. "
            "Do NOT guess wrong items (e.g., never call a motherboard a hard disk drive or a bulb a water bottle). "
            "Return STRICT JSON: {\"item_name\": string, \"confidence\": number (0-100)}."
        )
        body = {
            "contents": [{"parts": [{"text": prompt}, {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}}]}],
            "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(payload["candidates"][0]["content"]["parts"][0]["text"].strip())
        picked = str(parsed.get("item_name") or "").strip().lower()
        conf = max(0.0, min(99.5, float(parsed.get("confidence", 0.0))))
        mat = next((m for m in MATERIALS_50 if m["item_name"].lower() == picked), None)
        crop_b64 = _crop_to_base64_jpeg(orig_img)
        low = (mat is None) or conf < 55.0
        det = _build_detection(None if low else mat, conf, crop_b64, raw_label=picked)
        return {
            "success": True,
            "model_available": True,
            "engine": f"Gemini Vision ({model_name})",
            "is_mixed_waste": False,
            "object_count": 1,
            "primary": det,
            "detections": [det],
            "other_detected_objects": None,
            "raw_top5": [{"label": det["item_label"], "score": round(conf, 1)}],
            "confidence": round(conf, 1),
            "low_confidence": low,
            "is_confident": not low,
            "confidence_message_en": "Unable to identify this material confidently. Please verify or select the material manually.",
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            "predicted": det["item_label"],
            "item_name": det["db_item_name"],
            "category": det["category_label"],
            "material": det["material"],
            "action": det["recommended_action"],
            "recycling_classification": det["recycling_classification"],
        }
    except Exception as exc:
        logger.warning("Gemini Vision fallback to SigLIP 50-class ONNX (%s)", type(exc).__name__)
        return None


def classify_image(image_path: str) -> dict:
    """
    Main Classification Entrypoint (100% backward-compatible JSON contract).
    """
    if not os.path.isfile(image_path):
        return {
            "success": False,
            "model_available": is_model_available(),
            "error": "Image file not found on disk.",
            "primary": None,
            "detections": [],
            "raw_top5": [],
        }

    try:
        orig_img = Image.open(image_path).convert("RGB")
        w, h = orig_img.size
        if w < 32 or h < 32:
            return {
                "success": False,
                "model_available": is_model_available(),
                "error": "Image resolution too low for reliable computer vision analysis.",
                "primary": None,
                "detections": [],
                "raw_top5": [],
            }

        gem = _classify_with_gemini(orig_img)
        if gem is not None:
            return gem

        vs, st = _get_engine()
        if vs is None or st is None:
            return {
                "success": False,
                "model_available": False,
                "error": "AI inference engine not available.",
                "primary": None,
                "detections": [],
                "raw_top5": [],
            }

        crop_b64 = _crop_to_base64_jpeg(orig_img)

        # Guardrail 0: blank / blurry / featureless image
        sharpness, edge_density = _image_quality_stats(orig_img)
        if sharpness < 12.0 and edge_density < 0.015:
            det = _build_detection(None, 0.0, crop_b64, raw_label="low_entropy_unclear")
            return {
                "success": True,
                "model_available": True,
                "engine": f"EcoScrap 50-Material SigLIP Hybrid ({st['model_version']})",
                "is_mixed_waste": False,
                "object_count": 1,
                "primary": det,
                "detections": [det],
                "other_detected_objects": None,
                "raw_top5": [],
                "confidence": 0.0,
                "low_confidence": True,
                "is_confident": False,
                "confidence_message_en": "Image is unclear. Please upload a clearer photograph or select the item manually.",
                "confidence_message_kn": "ಚಿತ್ರ ಸ್ಪಷ್ಟವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಸ್ಪಷ್ಟವಾದ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
                "error": None,
                "predicted": det["item_label"],
                "item_name": "",
                "category": det["category_label"],
                "material": det["material"],
                "action": det["recommended_action"],
                "recycling_classification": det["recycling_classification"],
            }

        # 2-pass TTA vision embedding (original + horizontal flip)
        emb = _embed_tta(orig_img, vs, st["in_name"], use_tta=True)

        zs_sim = emb @ st["text_pos"].T
        vp_sim = emb @ st["proto_vis"].T
        pr_log = emb @ st["W"].T + st["b"]
        if not np.all(st["has_cls"]):
            pr_log = pr_log.copy()
            pr_log[~st["has_cls"]] = zs_sim[~st["has_cls"]] * st["zs_scale"]

        logits = (
            st["w_zs"] * (zs_sim * st["zs_scale"])
            + st["w_vp"] * (vp_sim * st["zs_scale"])
            + st["w_pr"] * pr_log
        )
        probs = _softmax(logits)
        order = np.argsort(-probs)
        top1_i = int(order[0])
        top1_p = float(probs[top1_i])

        # Sibling-aware margin (best score outside the predicted sibling group)
        other_mask = ~st["same_sib"][top1_i]
        best_other_p = float(np.max(probs[other_mask])) if np.any(other_mask) else 0.0
        ns_margin = top1_p - best_other_p

        max_zs = float(np.max(zs_sim))
        max_ood = float(np.max(emb @ st["text_ood"].T))
        ood_gap = max_zs - max_ood

        # Strict rejection gates — refuse to guess wrong when unclear or unrelated!
        reject = (
            max_zs < st["min_zs_sim"]
            or ood_gap < st["min_ood_gap"]
            or top1_p < st["min_prob"]
            or ns_margin < st["min_ns_margin"]
        )

        # Consistency check: if zero-shot embedding strongly prefers a DIFFERENT non-sibling group
        zs_best = int(np.argmax(zs_sim))
        if not reject and not st["same_sib"][top1_i, zs_best] and (float(zs_sim[zs_best]) - float(zs_sim[top1_i])) > 0.04:
            reject = True

        slugs = st["slugs"]
        raw_top5 = [
            {
                "label": MAT_BY_SLUG[slugs[int(i)]]["item_name"],
                "score": float(round(float(probs[int(i)]) * 100.0, 1)),
            }
            for i in order[:5]
        ]

        if reject:
            det = _build_detection(None, top1_p * 100.0, crop_b64, raw_label=f"uncertain:{slugs[top1_i]}")
            low_conf = True
        else:
            mat = MAT_BY_SLUG[slugs[top1_i]]
            det = _build_detection(mat, top1_p * 100.0, crop_b64, raw_label=slugs[top1_i])
            low_conf = False

        return {
            "success": True,
            "model_available": True,
            "engine": f"EcoScrap 50-Material SigLIP Hybrid ({st['model_version']})",
            "is_mixed_waste": False,
            "object_count": 1,
            "primary": det,
            "detections": [det],
            "other_detected_objects": None,
            "raw_top5": raw_top5,
            "confidence": det["confidence"],
            "low_confidence": low_conf,
            "is_confident": not low_conf,
            "confidence_message_en": "Unable to identify this material confidently. Please verify or select the material manually.",
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            "predicted": det["item_label"],
            "item_name": det["db_item_name"],
            "category": det["category_label"],
            "material": det["material"],
            "action": det["recommended_action"],
            "recycling_classification": det["recycling_classification"],
        }

    except Exception as exc:
        logger.exception("AI image classification error: %s", exc)
        return {
            "success": False,
            "model_available": True,
            "error": f"Image processing failed: {exc}",
            "primary": None,
            "detections": [],
            "raw_top5": [],
        }


def get_all_categories() -> list[dict]:
    return [
        {
            "key": k,
            "label": v["label"],
            "icon": v["icon"],
            "color": v["color"],
            "badge_class": v["badge_class"],
        }
        for k, v in TAXONOMY.items()
    ]


def get_recycling_decision(category_key: str) -> dict:
    cat = TAXONOMY.get(category_key, TAXONOMY["special_handling"])
    return {
        "label": cat.get("label", ""),
        "handling_category": cat.get("handling_category", HANDLING_UNKNOWN),
        "recycling_class": cat.get("recycling_class", HANDLING_UNKNOWN),
    }
