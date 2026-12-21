"""
EcoScrap v2 AI Engine — Dedicated 50-Class Vision-Language + Linear-Probe Classifier
with Calibrated Out-of-Distribution Rejection and Genuine YOLOv8n Multi-Object Detection.

Key Architectural Fixes over Legacy v1:
  1. Replaces ImageNet-1000 keyword hacks & 8-class WasteWise fallback with a dedicated
     50-class EcoScrap classifier built on a quantized Vision-Language ONNX encoder
     (SigLIP or CLIP, selected by validation metrics) + trained regularized linear probe
     blended with multi-prompt text prototypes.
  2. ZERO hardcoded image-specific overrides (no special cases for earbuds/watch/bulb).
  3. Calibrated rejection gates (min cosine similarity, OOD negative-prompt gap,
     top-1 calibrated probability, top-1 vs top-2 margin) — never blindly accepts
     an unrelated class or treats raw softmax as a guaranteed probability.
  4. Replaces fake 3x3 saliency grid cropping with genuine YOLOv8n ONNX bounding-box
     object detection (`utils/yolo_detector.py`) for multi-object / mixed-waste photos.
  5. Honest material descriptions strictly supported by visible object class; never
     invents copper %, polymer resin codes, battery chemistry, or precious metal content.
  6. Safe, low-RAM execution for Render Free Tier (single quantized vision encoder;
     text embeddings precomputed offline; enable_cpu_mem_arena=False).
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

from utils.ecoscrap_taxonomy import (
    CLASS_BY_SLUG,
    CLASS_SLUGS,
    ECOSCRAP_CLASSES,
    ECOSCRAP_MANUAL_MATERIAL_MSG,
    ECOSCRAP_UNKNOWN_MSG,
)
from utils.yolo_detector import detect_objects

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
VISION_ONNX_PATH = MODELS_DIR / "ecoscrap_vision_uint8.onnx"
CLASSIFIER_NPZ_PATH = MODELS_DIR / "ecoscrap_classifier_v2.npz"
META_JSON_PATH = MODELS_DIR / "ecoscrap_model_meta.json"
YOLO_ONNX_PATH = MODELS_DIR / "yolov8n.onnx"

# ---------------------------------------------------------------------------
# Backward-compatible handling categories & taxonomy summary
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
    HANDLING_REUSABLE: {"label": "Reusable", "description": "Item may be reusable after inspection."},
    HANDLING_REPAIRABLE: {"label": "Repairable", "description": "Item may be repairable before reuse."},
    HANDLING_EWASTE: {"label": "Electronic Waste", "description": "E-waste requiring certified collection and processing."},
    HANDLING_RECYCLABLE_SCRAP: {"label": "Recyclable Scrap", "description": "General scrap suited for sorting and recycling."},
    HANDLING_RECOVERABLE: {"label": "Recoverable Material", "description": "Material recoverable after manual sorting and grading."},
    HANDLING_NON_RECYCLABLE: {"label": "Non-Recyclable Waste", "description": "Residual non-recyclable waste."},
    HANDLING_SPECIAL: {"label": "Special Handling Required", "description": "Requires cautious handling and manual verification."},
    HANDLING_UNKNOWN: {"label": "Unknown / Needs Manual Verification", "description": ECOSCRAP_UNKNOWN_MSG},
}

CONFIDENCE_THRESHOLD = 40.0  # Calibrated display floor; real gating uses v2 NPZ thresholds

# Build compact backward-compatible TAXONOMY dict derived directly from ECOSCRAP_CLASSES
def _build_legacy_taxonomy() -> dict:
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
            "subcategories": {"items": {"label": "Electronic Waste Items", "items": {}}},
        },
        "metal_scrap": {
            "label": "Metal Scrap",
            "icon": "bi-gear-fill",
            "color": "#f59e0b",
            "badge_class": "bg-warning text-dark",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"items": {"label": "Metal Scrap Items", "items": {}}},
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
            "subcategories": {"items": {"label": "Plastic Scrap Items", "items": {}}},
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
            "subcategories": {"items": {"label": "Paper & Cardboard Items", "items": {}}},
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
            "subcategories": {"items": {"label": "Glass Scrap Items", "items": {}}},
        },
        "other_materials": {
            "label": "Rubber & Other Scrap",
            "icon": "bi-boxes",
            "color": "#64748b",
            "badge_class": "bg-secondary",
            "recycling_class": "Recyclable Scrap",
            "handling_category": HANDLING_RECYCLABLE_SCRAP,
            "is_ewaste": False,
            "is_recyclable": True,
            "is_scrap": True,
            "subcategories": {"items": {"label": "Other Scrap Items", "items": {}}},
        },
        "special_handling": {
            "label": "Manual Verification Required",
            "icon": "bi-exclamation-triangle-fill",
            "color": "#d97706",
            "badge_class": "bg-warning text-dark",
            "recycling_class": HANDLING_UNKNOWN,
            "handling_category": HANDLING_UNKNOWN,
            "is_ewaste": False,
            "is_recyclable": False,
            "is_scrap": False,
            "subcategories": {
                "hazardous_items": {
                    "label": "Unverified / Low Confidence",
                    "items": {
                        "unknown_material": {
                            "label": "Unidentified Object",
                            "material": ECOSCRAP_MANUAL_MATERIAL_MSG,
                            "is_reusable": False,
                            "handling_category": HANDLING_UNKNOWN,
                            "action": ECOSCRAP_UNKNOWN_MSG,
                            "db_item_name": "",
                        }
                    },
                }
            },
        },
    }
    for cls in ECOSCRAP_CLASSES:
        ck = cls["sub_category_key"]
        if ck in cats:
            cats[ck]["subcategories"]["items"]["items"][cls["slug"]] = {
                "label": cls["label"],
                "material": cls["material"],
                "is_reusable": False,
                "handling_category": HANDLING_EWASTE if cls["is_ewaste"] else HANDLING_RECYCLABLE_SCRAP,
                "action": cls["action"],
                "db_item_name": cls["db_item_name"],
            }
    return cats


TAXONOMY = _build_legacy_taxonomy()

# ---------------------------------------------------------------------------
# Lazy-loaded EcoScrap v2 ONNX Vision Engine
# ---------------------------------------------------------------------------
_vision_sess = None
_clf_state: dict | None = None
_engine_loaded = False
_ENGINE_LOCK = threading.Lock()


def _l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    denom = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(denom, 1e-12)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.maximum(np.sum(e), 1e-12)


def _load_v2_engine():
    global _vision_sess, _clf_state, _engine_loaded
    if _engine_loaded:
        return _vision_sess, _clf_state
    with _ENGINE_LOCK:
        if _engine_loaded:
            return _vision_sess, _clf_state
        _engine_loaded = True
        if not (VISION_ONNX_PATH.exists() and CLASSIFIER_NPZ_PATH.exists()):
            logger.error("EcoScrap v2 model files missing in %s", MODELS_DIR)
            return None, None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = False
            is_low_ram = bool(os.getenv("RENDER") or os.getenv("LOW_RAM_MODE"))
            opts.intra_op_num_threads = 1 if is_low_ram else 2
            opts.inter_op_num_threads = 1

            _vision_sess = ort.InferenceSession(str(VISION_ONNX_PATH), opts, providers=["CPUExecutionProvider"])
            data = np.load(str(CLASSIFIER_NPZ_PATH), allow_pickle=False)
            _clf_state = {
                "arch": str(data["arch"][0]),
                "model_version": str(data["model_version"][0]),
                "class_slugs": [str(s) for s in data["class_slugs"]],
                "text_pos": data["text_pos"].astype(np.float32),
                "text_ood": data["text_ood"].astype(np.float32),
                "W_full": data["W_full"].astype(np.float32),
                "b_full": data["b_full"].astype(np.float32),
                "has_class": data["has_class"].astype(bool),
                "alpha": float(data["alpha"][0]),
                "zs_scale": float(data["zs_scale"][0]),
                "min_zs_sim": float(data["min_zs_sim"][0]),
                "min_ood_gap": float(data["min_ood_gap"][0]),
                "min_prob": float(data["min_prob"][0]),
                "min_margin": float(data["min_margin"][0]),
                "in_name": _vision_sess.get_inputs()[0].name,
                "out_name": "pooler_output" if str(data["arch"][0]) == "siglip" else "image_embeds",
            }
            logger.info("Loaded EcoScrap v2 engine: %s", _clf_state["model_version"])
        except Exception as exc:
            logger.exception("Failed to load EcoScrap v2 engine: %s", exc)
            _vision_sess = None
            _clf_state = None
    return _vision_sess, _clf_state


def get_model_version() -> str:
    _, state = _load_v2_engine()
    if state:
        return state["model_version"]
    return "unavailable"


def is_model_available() -> bool:
    vs, state = _load_v2_engine()
    return vs is not None and state is not None


def _preprocess_for_backbone(img: Image.Image, arch: str) -> np.ndarray:
    rgb = img.convert("RGB")
    if arch == "siglip":
        resized = rgb.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
    else:
        w, h = rgb.size
        scale = 224.0 / min(w, h)
        nw, nh = max(224, int(round(w * scale))), max(224, int(round(h * scale)))
        resized = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - 224) // 2
        top = (nh - 224) // 2
        cropped = resized.crop((left, top, left + 224, top + 224))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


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


def _crop_to_base64_jpeg(crop_img: Image.Image, max_dim: int = 200) -> str:
    work = crop_img.copy()
    work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_unknown_detection(
    reason: str,
    raw_score: float,
    region_name: str,
    crop_b64: str | None,
    bbox: list[int] | None = None,
    top5: list[dict] | None = None,
) -> dict:
    return {
        "item_key": "unknown_material",
        "item_label": "Manual Verification Required",
        "object_name": "Manual Verification Required",
        "material": ECOSCRAP_MANUAL_MATERIAL_MSG,
        "is_ewaste": False,
        "is_recyclable": False,
        "is_reusable": False,
        "is_scrap": False,
        "handling_category": HANDLING_UNKNOWN,
        "recommended_action": ECOSCRAP_UNKNOWN_MSG,
        "level_1_category": "Manual Verification Required",
        "level_2_subcategory": "Low Confidence / Out-of-Distribution",
        "level_3_item": "Manual Verification Required",
        "level_4_material": ECOSCRAP_MANUAL_MATERIAL_MSG,
        "level_5_recycling_class": HANDLING_UNKNOWN,
        "level_6_recommended_action": ECOSCRAP_UNKNOWN_MSG,
        "category_key": "special_handling",
        "category_label": "Manual Verification Required",
        "subcategory_label": "Uncertain Prediction",
        "confidence": float(round(max(0.0, min(100.0, raw_score)), 1)),
        "score_explanation": reason,
        "icon": "bi-question-circle-fill",
        "color": "#d97706",
        "badge_class": "bg-warning text-dark",
        "region_name": region_name,
        "bbox": bbox,
        "crop_image": crop_b64,
        "raw_label": reason,
        "db_item_name": "",
        "recycling_classification": HANDLING_UNKNOWN,
        "is_confident": False,
        "top_k": top5 or [],
    }


def _classify_crop(
    patch: Image.Image,
    vs,
    state: dict,
    region_name: str = "Primary Object",
    bbox: list[int] | None = None,
    coco_hint: str | None = None,
) -> tuple[dict, list[dict], dict]:
    """
    Classify a single image or genuine detected crop using EcoScrap v2.
    Returns (detection_dict, top5_list, diagnostics_dict).
    """
    crop_b64 = _crop_to_base64_jpeg(patch)

    # Guardrail 0: featureless / blank / solid-color input
    sharpness, edge_density = _image_quality_stats(patch)
    if sharpness < 12.0 and edge_density < 0.015:
        det = _build_unknown_detection(
            reason="Image appears blank, blurry, or lacks visible object detail.",
            raw_score=0.0,
            region_name=region_name,
            crop_b64=crop_b64,
            bbox=bbox,
        )
        return det, [], {"rejected": True, "reason": "low_entropy"}

    tens = _preprocess_for_backbone(patch, state["arch"])
    emb_raw = vs.run([state["out_name"]], {state["in_name"]: tens})[0][0].astype(np.float32)
    emb = _l2_norm(emb_raw)

    # Zero-shot multi-prompt cosine similarity + trained linear-probe logits
    zs_sim = emb @ state["text_pos"].T  # [50]
    zs_log = zs_sim * state["zs_scale"]
    pr_log = emb @ state["W_full"].T + state["b_full"]
    has_c = state["has_class"]
    if not np.all(has_c):
        pr_log = pr_log.copy()
        pr_log[~has_c] = zs_log[~has_c]

    alpha = state["alpha"]
    logits = alpha * pr_log + (1.0 - alpha) * zs_log
    probs = _softmax(logits)

    order = np.argsort(-probs)
    top1_i = int(order[0])
    top2_i = int(order[1]) if len(order) > 1 else top1_i
    top1_prob = float(probs[top1_i])
    top2_prob = float(probs[top2_i])
    margin_p = top1_prob - top2_prob

    top1_zs = float(zs_sim[top1_i])
    max_zs = float(np.max(zs_sim))
    max_ood = float(np.max(emb @ state["text_ood"].T))
    ood_gap = max_zs - max_ood

    slugs = state["class_slugs"]
    top5 = []
    for idx in order[:5]:
        c_slug = slugs[int(idx)]
        c_meta = CLASS_BY_SLUG[c_slug]
        top5.append({
            "slug": c_slug,
            "label": c_meta["label"],
            "category": c_meta["super_category"],
            "score": round(float(probs[int(idx)]) * 100.0, 1),
            "similarity": round(float(zs_sim[int(idx)]), 3),
        })

    # Calibrated validation rejection checks (never force unrelated classes!)
    reject_reasons = []
    if max_zs < state["min_zs_sim"]:
        reject_reasons.append(f"visual similarity below threshold ({max_zs:.3f} < {state['min_zs_sim']:.3f})")
    if ood_gap < state["min_ood_gap"]:
        reject_reasons.append(f"closer to non-scrap / unrelated objects (gap {ood_gap:.3f} < {state['min_ood_gap']:.3f})")
    if top1_prob < state["min_prob"]:
        reject_reasons.append(f"calibrated score below threshold ({top1_prob*100:.1f}% < {state['min_prob']*100:.1f}%)")
    if margin_p < state["min_margin"]:
        reject_reasons.append(
            f"ambiguous between {CLASS_BY_SLUG[slugs[top1_i]]['label']} and {CLASS_BY_SLUG[slugs[top2_i]]['label']} "
            f"(margin {margin_p*100:.1f}%)"
        )

    # Class consistency check: if top-1 linear-probe prediction strongly disagrees with zero-shot visual similarity
    top1_zs_idx = int(np.argmax(zs_sim))
    if top1_i != top1_zs_idx and (float(zs_sim[top1_zs_idx]) - top1_zs) > 0.045:
        reject_reasons.append(
            f"model head disagreed with visual embedding ({CLASS_BY_SLUG[slugs[top1_i]]['label']} vs "
            f"{CLASS_BY_SLUG[slugs[top1_zs_idx]]['label']})"
        )

    diag = {
        "rejected": bool(reject_reasons),
        "reasons": reject_reasons,
        "top1_slug": slugs[top1_i],
        "top1_prob": round(top1_prob, 4),
        "margin": round(margin_p, 4),
        "top1_zs_sim": round(top1_zs, 4),
        "max_ood_sim": round(max_ood, 4),
        "ood_gap": round(ood_gap, 4),
        "coco_hint": coco_hint,
    }

    if reject_reasons:
        det = _build_unknown_detection(
            reason="Manual check required: " + "; ".join(reject_reasons) + ".",
            raw_score=top1_prob * 100.0,
            region_name=region_name,
            crop_b64=crop_b64,
            bbox=bbox,
            top5=top5,
        )
        return det, top5, diag

    cls_slug = slugs[top1_i]
    cls_meta = CLASS_BY_SLUG[cls_slug]
    cat_key = cls_meta["sub_category_key"]
    cat_info = TAXONOMY.get(cat_key, TAXONOMY["other_materials"])
    conf_pct = round(top1_prob * 100.0, 1)
    handling_cat = HANDLING_EWASTE if cls_meta["is_ewaste"] else HANDLING_RECYCLABLE_SCRAP

    explanation = (
        f"Calibrated relative score across 50 EcoScrap classes (margin vs next class: {margin_p*100:.1f}%, "
        f"visual match: {top1_zs:.2f}). This is a model estimate, not a guaranteed probability — please confirm."
    )

    det = {
        "item_key": cls_slug,
        "item_label": cls_meta["label"],
        "object_name": cls_meta["label"],
        "material": cls_meta["material"],
        "is_ewaste": cls_meta["is_ewaste"],
        "is_recyclable": cls_meta["is_recyclable"],
        "is_reusable": False,
        "is_scrap": True,
        "handling_category": handling_cat,
        "recommended_action": cls_meta["action"],
        "level_1_category": cls_meta["super_category"],
        "level_2_subcategory": cat_info["label"],
        "level_3_item": cls_meta["label"],
        "level_4_material": cls_meta["material"],
        "level_5_recycling_class": handling_cat,
        "level_6_recommended_action": cls_meta["action"],
        "category_key": cat_key,
        "category_label": cls_meta["super_category"],
        "subcategory_label": cat_info["label"],
        "confidence": float(conf_pct),
        "score_explanation": explanation,
        "icon": cat_info["icon"],
        "color": cat_info["color"],
        "badge_class": cat_info["badge_class"],
        "region_name": region_name,
        "bbox": bbox,
        "crop_image": crop_b64,
        "raw_label": cls_slug,
        "db_item_name": cls_meta["db_item_name"],
        "recycling_classification": handling_cat,
        "is_confident": True,
        "top_k": top5,
    }
    return det, top5, diag


# ---------------------------------------------------------------------------
# Optional Tier-0 Gemini Vision API (only when operator sets GEMINI_API_KEY)
# ---------------------------------------------------------------------------
def _classify_with_gemini(orig_img: Image.Image) -> dict | None:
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

        slug_labels = [f"{c['slug']} ({c['label']})" for c in ECOSCRAP_CLASSES]
        prompt = (
            "Classify the primary visible object in this photograph into ONE of the 50 EcoScrap classes "
            f"[{', '.join(slug_labels)}], or 'unknown' if it is unrelated, blurry, or ambiguous. "
            "Do NOT guess an unrelated class. Do NOT invent copper %, polymer resin codes, or battery chemistry. "
            "Return STRICT JSON: "
            "{\"class_slug\": string, \"confidence\": number (0-100), \"material_note\": string}."
        )
        body = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }],
            "generationConfig": {"temperature": 0.0, "response_mime_type": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        parsed = json.loads(payload["candidates"][0]["content"]["parts"][0]["text"].strip())
        slug = str(parsed.get("class_slug") or "").strip().lower()
        conf = max(0.0, min(99.0, float(parsed.get("confidence", 0.0))))
        crop_b64 = _crop_to_base64_jpeg(orig_img)
        if slug not in CLASS_BY_SLUG or conf < 55.0:
            det = _build_unknown_detection(
                reason="External vision model was uncertain or item is outside EcoScrap classes.",
                raw_score=conf,
                region_name="Full Photograph",
                crop_b64=crop_b64,
            )
            return {
                "success": True,
                "model_available": True,
                "model_version": f"gemini-{model_name}",
                "engine": f"Gemini Vision ({model_name})",
                "is_mixed_waste": False,
                "object_count": 1,
                "image_size": list(orig_img.size),
                "primary": det,
                "detections": [det],
                "other_detected_objects": None,
                "raw_top5": [],
                "confidence": round(conf, 1),
                "low_confidence": True,
                "is_confident": False,
                "confidence_message_en": ECOSCRAP_UNKNOWN_MSG,
                "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಸರಿಯಾದ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
                "error": None,
                "predicted": det["item_label"],
                "item_name": "",
                "category": det["category_label"],
                "material": det["material"],
                "action": det["recommended_action"],
                "recycling_classification": det["recycling_classification"],
            }

        c_meta = CLASS_BY_SLUG[slug]
        cat_info = TAXONOMY.get(c_meta["sub_category_key"], TAXONOMY["other_materials"])
        handling_cat = HANDLING_EWASTE if c_meta["is_ewaste"] else HANDLING_RECYCLABLE_SCRAP
        det = {
            "item_key": slug,
            "item_label": c_meta["label"],
            "object_name": c_meta["label"],
            "material": c_meta["material"],
            "is_ewaste": c_meta["is_ewaste"],
            "is_recyclable": c_meta["is_recyclable"],
            "is_reusable": False,
            "is_scrap": True,
            "handling_category": handling_cat,
            "recommended_action": c_meta["action"],
            "level_1_category": c_meta["super_category"],
            "level_2_subcategory": cat_info["label"],
            "level_3_item": c_meta["label"],
            "level_4_material": c_meta["material"],
            "level_5_recycling_class": handling_cat,
            "level_6_recommended_action": c_meta["action"],
            "category_key": c_meta["sub_category_key"],
            "category_label": c_meta["super_category"],
            "subcategory_label": cat_info["label"],
            "confidence": round(conf, 1),
            "score_explanation": "External multimodal model estimate — please verify visually before confirming.",
            "icon": cat_info["icon"],
            "color": cat_info["color"],
            "badge_class": cat_info["badge_class"],
            "region_name": "Primary Object",
            "bbox": [0, 0, orig_img.size[0], orig_img.size[1]],
            "crop_image": crop_b64,
            "raw_label": slug,
            "db_item_name": c_meta["db_item_name"],
            "recycling_classification": handling_cat,
            "is_confident": True,
            "top_k": [{"slug": slug, "label": c_meta["label"], "category": c_meta["super_category"], "score": round(conf, 1)}],
        }
        return {
            "success": True,
            "model_available": True,
            "model_version": f"gemini-{model_name}",
            "engine": f"Gemini Vision ({model_name})",
            "is_mixed_waste": False,
            "object_count": 1,
            "image_size": list(orig_img.size),
            "primary": det,
            "detections": [det],
            "other_detected_objects": None,
            "raw_top5": det["top_k"],
            "confidence": round(conf, 1),
            "low_confidence": False,
            "is_confident": True,
            "confidence_message_en": ECOSCRAP_UNKNOWN_MSG,
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಸರಿಯಾದ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            "predicted": det["item_label"],
            "item_name": c_meta["db_item_name"],
            "category": det["category_label"],
            "material": det["material"],
            "action": det["recommended_action"],
            "recycling_classification": det["recycling_classification"],
        }
    except Exception as exc:
        logger.warning("Gemini Vision fallback to local EcoScrap v2 ONNX (%s)", type(exc).__name__)
        return None


# ---------------------------------------------------------------------------
# PUBLIC ENTRYPOINT: classify_image
# ---------------------------------------------------------------------------
def classify_image(image_path: str) -> dict:
    """
    Run EcoScrap v2 classification + genuine YOLOv8n multi-object localization.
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

        gemini_res = _classify_with_gemini(orig_img)
        if gemini_res is not None:
            return gemini_res

        vs, state = _load_v2_engine()
        if vs is None or state is None:
            return {
                "success": False,
                "model_available": False,
                "error": "EcoScrap v2 ONNX model is not loaded. Please select the item manually.",
                "primary": None,
                "detections": [],
                "raw_top5": [],
            }

        # Step 1: Genuine bounding-box object detection via YOLOv8n ONNX (toggleable via ENABLE_YOLO_DETECTOR=0)
        yolo_enabled = os.getenv("ENABLE_YOLO_DETECTOR", "1").strip().lower() not in ("0", "false", "no")
        boxes = detect_objects(orig_img, YOLO_ONNX_PATH, conf_thresh=0.35, iou_thresh=0.45, max_det=6) if yolo_enabled else []

        # Filter to distinct non-trivial objects for multi-object reporting
        distinct_boxes = []
        for b in boxes:
            bx1, by1, bx2, by2 = b["bbox"]
            area_frac = ((bx2 - bx1) * (by2 - by1)) / float(w * h)
            if area_frac >= 0.035 and (bx2 - bx1) >= 40 and (by2 - by1) >= 40:
                distinct_boxes.append(b)

        # Step 2: Classify full image as primary context
        full_det, full_top5, full_diag = _classify_crop(
            orig_img, vs, state, region_name="Full Photograph", bbox=[0, 0, w, h]
        )

        # Step 3: If YOLOv8n genuinely found >= 2 distinct objects, classify each box individually
        final_detections: list[dict] = []
        is_mixed = False
        if len(distinct_boxes) >= 2:
            per_box_dets: list[dict] = []
            for idx, b in enumerate(distinct_boxes):
                bx1, by1, bx2, by2 = b["bbox"]
                # Add modest 6% context padding around detected bounding box
                pw = int((bx2 - bx1) * 0.06)
                ph = int((by2 - by1) * 0.06)
                px1, py1 = max(0, bx1 - pw), max(0, by1 - ph)
                px2, py2 = min(w, bx2 + pw), min(h, by2 + ph)
                patch = orig_img.crop((px1, py1, px2, py2))
                det_b, _, _ = _classify_crop(
                    patch, vs, state,
                    region_name=f"Detected Object #{idx + 1}",
                    bbox=[bx1, by1, bx2, by2],
                    coco_hint=b["coco_label"],
                )
                det_b["detector_score"] = round(float(b["det_score"]) * 100.0, 1)
                det_b["detector_coco_label"] = b["coco_label"]
                per_box_dets.append(det_b)

            confident_boxes = [d for d in per_box_dets if d["is_confident"]]
            unique_items = {d["item_key"] for d in confident_boxes}
            if len(confident_boxes) >= 2 and len(unique_items) >= 2:
                # Real multi-object mixed-waste scene detected by YOLOv8n!
                confident_boxes.sort(key=lambda d: d["confidence"], reverse=True)
                final_detections = confident_boxes
                is_mixed = True
            elif len(per_box_dets) >= 2:
                # Multiple boxes found, but individual crops were uncertain — expose them honestly for manual verification
                final_detections = per_box_dets
                is_mixed = False
        elif len(distinct_boxes) == 1:
            # If a single tight object box was found and full image was uncertain, try classifying the cropped object too
            b = distinct_boxes[0]
            bx1, by1, bx2, by2 = b["bbox"]
            area_frac = ((bx2 - bx1) * (by2 - by1)) / float(w * h)
            if not full_det["is_confident"] and 0.06 <= area_frac <= 0.85:
                pw = int((bx2 - bx1) * 0.08)
                ph = int((by2 - by1) * 0.08)
                patch = orig_img.crop((max(0, bx1 - pw), max(0, by1 - ph), min(w, bx2 + pw), min(h, by2 + ph)))
                box_det, box_top5, box_diag = _classify_crop(
                    patch, vs, state, region_name="Primary Object", bbox=[bx1, by1, bx2, by2], coco_hint=b["coco_label"]
                )
                if box_det["is_confident"]:
                    full_det, full_top5, full_diag = box_det, box_top5, box_diag
            else:
                full_det["bbox"] = [bx1, by1, bx2, by2]

        if not final_detections:
            final_detections = [full_det]

        primary = final_detections[0]
        primary_conf = float(primary["confidence"])
        is_low_conf = not bool(primary.get("is_confident", False))

        raw_top5 = [
            {"label": item["label"], "category": item["category"], "score": item["score"]}
            for item in (primary.get("top_k") or full_top5)
        ]

        return {
            "success": True,
            "model_available": True,
            "model_version": state["model_version"],
            "engine": f"EcoScrap v2 ({state['arch'].upper()} Vision-Language + Linear Probe + YOLOv8n Detector)",
            "detector_box_count": len(distinct_boxes),
            "is_mixed_waste": is_mixed,
            "object_count": len(final_detections),
            "image_size": [w, h],
            "primary": primary,
            "detections": final_detections,
            "other_detected_objects": [d["item_label"] for d in final_detections[1:]] if is_mixed else None,
            "raw_top5": raw_top5,
            "diagnostics": full_diag,
            "confidence": primary_conf,
            "low_confidence": is_low_conf,
            "is_confident": not is_low_conf,
            "confidence_message_en": ECOSCRAP_UNKNOWN_MSG,
            "confidence_message_kn": "ಈ ವಸ್ತುವನ್ನು ನಿಖರವಾಗಿ ಗುರುತಿಸಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಸರಿಯಾದ ವಸ್ತುವನ್ನು ಕೈಯಾರೆ ಆಯ್ಕೆಮಾಡಿ.",
            "error": None,
            # Legacy compatibility fields
            "predicted": primary.get("item_label", "Manual Verification Required"),
            "item_name": primary.get("db_item_name", "") if not is_low_conf else "",
            "category": primary.get("category_label", "Manual Verification Required"),
            "material": primary.get("material", ECOSCRAP_MANUAL_MATERIAL_MSG),
            "action": primary.get("recommended_action", ECOSCRAP_UNKNOWN_MSG),
            "recycling_classification": primary.get("recycling_classification", HANDLING_UNKNOWN),
        }

    except Exception as exc:
        logger.exception("EcoScrap v2 classification error: %s", exc)
        return {
            "success": False,
            "model_available": is_model_available(),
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
