"""
EcoScrap v2 Vision-Language Benchmark, Linear-Probe Training, Calibration & Export.

Benchmarks 4 candidate architectures on the leak-free 70/15/15 dataset split:
  1. SigLIP Base-16-224 Zero-Shot (multi-prompt ensemble)
  2. CLIP ViT-B/32 Zero-Shot (multi-prompt ensemble)
  3. SigLIP Hybrid (Augmented LogisticRegression Linear Probe + Text Prototype Blend)
  4. CLIP Hybrid (Augmented LogisticRegression Linear Probe + Text Prototype Blend)

Selects the winning architecture strictly using validation-set metrics, calibrates
OOD/uncertainty rejection thresholds strictly on the validation split (never test!),
and evaluates ONCE on the untouched 15% test split.

Exports deployment artifacts (compatible with Render Free Tier 512 MB RAM & GitHub <100 MB):
  - models/ecoscrap_vision_uint8.onnx     (single quantized vision encoder only)
  - models/ecoscrap_classifier_v2.npz     (text embeddings, OOD prompts, linear probe, calibration)
  - models/ecoscrap_model_meta.json       (architecture, version, exact metrics, dataset summary)
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.ecoscrap_taxonomy import (  # noqa: E402
    CLASS_SLUGS,
    ECOSCRAP_CLASSES,
    OOD_NEGATIVE_PROMPTS,
)

CACHE_DIR = BASE_DIR / "_ml_cache"
SPLITS_DIR = BASE_DIR / "dataset" / "splits"
MODELS_DIR = BASE_DIR / "models"


def l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    denom = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(denom, 1e-12)


def make_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def preprocess_image(img: Image.Image, arch: str) -> np.ndarray:
    """Exact backbone preprocessing returning NCHW float32 tensor [1, 3, 224, 224]."""
    rgb = img.convert("RGB")
    if arch == "siglip":
        # SigLIP uses 224x224 bicubic resize, mean=0.5, std=0.5
        resized = rgb.resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
    else:
        # CLIP ViT-B/32: resize shortest edge to 224, center crop 224x224, CLIP norm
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


def augment_image(img: Image.Image, rng: random.Random) -> list[Image.Image]:
    """Generate label-preserving augmented views for the training split ONLY."""
    rgb = img.convert("RGB")
    # Horizontal flip + mild brightness/contrast jitter for fast, high-signal CPU linear probing
    views = [rgb]
    flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    b_img = ImageEnhance.Brightness(flipped).enhance(rng.uniform(0.90, 1.12))
    views.append(ImageEnhance.Contrast(b_img).enhance(rng.uniform(0.90, 1.12)))
    return views


def encode_texts(arch: str, texts: list[str]) -> np.ndarray:
    """Encode list of text strings into L2-normalized embeddings [N, D]."""
    folder = CACHE_DIR / arch
    tok_raw = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok = tok_raw.compile() if hasattr(tok_raw, "compile") else tok_raw
    ts = make_ort_session(folder / "text_model_quantized.onnx")
    out_name = "pooler_output" if arch == "siglip" else "text_embeds"
    max_len = 64 if arch == "siglip" else 77
    pad_id = 1 if arch == "siglip" else 0

    rows = []
    for txt in texts:
        enc = tok.encode(txt)
        ids = list(enc.ids)[:max_len]
        if arch == "siglip" and (not ids or ids[-1] != 1):
            ids = ids[: max_len - 1] + [1]
        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))
        arr = np.array([ids], dtype=np.int64)
        out = ts.run([out_name], {"input_ids": arr})[0][0]
        rows.append(out.astype(np.float32))
    return l2_norm(np.stack(rows, axis=0))


def encode_images_split(arch: str, split: str, augment: bool = False, rng_seed: int = 42):
    """Extract L2-normalized image embeddings for dataset/splits/<split>."""
    folder = CACHE_DIR / arch
    vs = make_ort_session(folder / "vision_model_uint8.onnx")
    out_name = "pooler_output" if arch == "siglip" else "image_embeds"
    in_name = vs.get_inputs()[0].name
    rng = random.Random(rng_seed)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    paths: list[str] = []
    ood_xs: list[np.ndarray] = []
    ood_paths: list[str] = []

    split_dir = SPLITS_DIR / split
    t0 = time.time()
    for idx, slug in enumerate(CLASS_SLUGS):
        cdir = split_dir / slug
        if not cdir.exists():
            continue
        files = sorted(p for p in cdir.glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        for fp in files:
            try:
                with Image.open(fp) as im:
                    imgs = augment_image(im, rng) if augment else [im.convert("RGB")]
                    for v_im in imgs:
                        tens = preprocess_image(v_im, arch)
                        emb = vs.run([out_name], {in_name: tens})[0][0].astype(np.float32)
                        xs.append(emb)
                        ys.append(idx)
                        paths.append(str(fp))
                        if len(xs) % 200 == 0:
                            print(f"    [{arch}] {split} encoded {len(xs)} views ({time.time()-t0:.0f}s)...", flush=True)
            except Exception:
                continue

    ood_dir = split_dir / "ood_negative"
    if ood_dir.exists() and not augment:
        for fp in sorted(p for p in ood_dir.glob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")):
            try:
                with Image.open(fp) as im:
                    tens = preprocess_image(im, arch)
                    emb = vs.run([out_name], {in_name: tens})[0][0].astype(np.float32)
                    ood_xs.append(emb)
                    ood_paths.append(str(fp))
            except Exception:
                continue

    elapsed = time.time() - t0
    X = l2_norm(np.stack(xs, axis=0)) if xs else np.zeros((0, 768 if arch == "siglip" else 512), dtype=np.float32)
    y = np.array(ys, dtype=np.int32)
    X_ood = l2_norm(np.stack(ood_xs, axis=0)) if ood_xs else np.zeros((0, X.shape[1]), dtype=np.float32)
    print(f"  [{arch}] {split:<5} aug={str(augment):<5}: pos={len(X):>4} ood={len(X_ood):>3} ({elapsed:.1f}s)", flush=True)
    return X, y, paths, X_ood, ood_paths


def build_text_prototypes(arch: str) -> tuple[np.ndarray, np.ndarray]:
    """Build averaged L2-normalized text prototypes for all 50 classes + OOD negative prompts."""
    class_vecs = []
    for cls in ECOSCRAP_CLASSES:
        embs = encode_texts(arch, cls["prompts"])
        class_vecs.append(l2_norm(embs.mean(axis=0)))
    text_pos = l2_norm(np.stack(class_vecs, axis=0)).astype(np.float32)  # [50, D]
    text_ood = encode_texts(arch, OOD_NEGATIVE_PROMPTS).astype(np.float32)  # [M, D]
    return text_pos, text_ood


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def eval_zero_shot(X: np.ndarray, y: np.ndarray, text_pos: np.ndarray) -> dict:
    sims = X @ text_pos.T
    preds = np.argmax(sims, axis=1)
    acc = float(accuracy_score(y, preds))
    p, r, f1, _ = precision_recall_fscore_support(y, preds, average="macro", zero_division=0)
    return {"acc": acc, "precision": float(p), "recall": float(r), "macro_f1": float(f1), "sims": sims}


def train_and_eval_arch(arch: str) -> dict:
    print(f"\n{'='*65}\nBACKBONE: {arch.upper()}\n{'='*65}", flush=True)
    text_pos, text_ood = build_text_prototypes(arch)
    X_tr, y_tr, _, _, _ = encode_images_split(arch, "train", augment=True, rng_seed=42)
    X_val, y_val, p_val, X_val_ood, _ = encode_images_split(arch, "val", augment=False)
    X_te, y_te, p_te, X_te_ood, p_te_ood = encode_images_split(arch, "test", augment=False)

    # 1. Zero-shot baseline on validation split
    zs_val = eval_zero_shot(X_val, y_val, text_pos)
    print(f"  Zero-Shot Val  -> acc={zs_val['acc']*100:.1f}%  macro_f1={zs_val['macro_f1']*100:.1f}%", flush=True)

    # 2. Train class-balanced regularized LogisticRegression linear probe on augmented train split
    present_classes = np.unique(y_tr)
    best_cfg = None
    best_score = -1.0

    # Zero-shot cosine logits scaled to comparable dynamic range
    zs_val_logits = zs_val["sims"] * (10.0 if arch == "siglip" else 14.0)

    for C in (0.5, 1.5, 4.0, 10.0):
        clf = LogisticRegression(
            C=C,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr, y_tr)

        # Align probe weights to full 50-class matrix (missing classes fall back strictly to text prototype!)
        D = X_tr.shape[1]
        W_full = np.zeros((len(CLASS_SLUGS), D), dtype=np.float32)
        b_full = np.zeros((len(CLASS_SLUGS),), dtype=np.float32)
        has_class = np.zeros((len(CLASS_SLUGS),), dtype=bool)
        for row_i, cls_idx in enumerate(clf.classes_):
            W_full[cls_idx] = clf.coef_[row_i].astype(np.float32)
            b_full[cls_idx] = float(clf.intercept_[row_i])
            has_class[cls_idx] = True

        probe_val_logits = X_val @ W_full.T + b_full
        # Where a class had 0 train samples, copy its scaled zero-shot logit so blend doesn't penalize it
        for ci in range(len(CLASS_SLUGS)):
            if not has_class[ci]:
                probe_val_logits[:, ci] = zs_val_logits[:, ci]

        for alpha in (0.0, 0.35, 0.50, 0.65, 0.80, 1.0):
            blend = alpha * probe_val_logits + (1.0 - alpha) * zs_val_logits
            preds = np.argmax(blend, axis=1)
            acc = float(accuracy_score(y_val, preds))
            _, _, f1, _ = precision_recall_fscore_support(y_val, preds, average="macro", zero_division=0)
            score = 0.6 * float(f1) + 0.4 * acc
            if score > best_score:
                best_score = score
                best_cfg = {
                    "C": C,
                    "alpha": alpha,
                    "W_full": W_full,
                    "b_full": b_full,
                    "has_class": has_class,
                    "val_acc": acc,
                    "val_macro_f1": float(f1),
                    "zs_scale": 10.0 if arch == "siglip" else 14.0,
                }

    print(
        f"  Hybrid Best Val-> C={best_cfg['C']} alpha={best_cfg['alpha']} "
        f"acc={best_cfg['val_acc']*100:.1f}%  macro_f1={best_cfg['val_macro_f1']*100:.1f}%",
        flush=True,
    )

    # 3. Calibrate OOD rejection + uncertainty margin strictly on validation split
    zs_scale = best_cfg["zs_scale"]
    alpha = best_cfg["alpha"]
    W = best_cfg["W_full"]
    b = best_cfg["b_full"]
    has_c = best_cfg["has_class"]

    def score_batch(X: np.ndarray):
        zs_sim = X @ text_pos.T
        zs_log = zs_sim * zs_scale
        pr_log = X @ W.T + b
        if not np.all(has_c):
            for ci in range(len(CLASS_SLUGS)):
                if not has_c[ci]:
                    pr_log[:, ci] = zs_log[:, ci]
        logits = alpha * pr_log + (1.0 - alpha) * zs_log
        probs = softmax(logits, temp=1.0)
        sorted_p = np.sort(probs, axis=1)
        top1_idx = np.argmax(probs, axis=1)
        top1_p = sorted_p[:, -1]
        margin_p = sorted_p[:, -1] - sorted_p[:, -2]
        top1_zs = np.max(zs_sim, axis=1)
        max_ood_zs = np.max(X @ text_ood.T, axis=1)
        ood_gap = top1_zs - max_ood_zs
        return top1_idx, top1_p, margin_p, top1_zs, ood_gap, probs, zs_sim

    v_idx, v_p, v_margin, v_zs, v_gap, _, _ = score_batch(X_val)
    if len(X_val_ood) > 0:
        _, vo_p, vo_margin, vo_zs, vo_gap, _, _ = score_batch(X_val_ood)
    else:
        vo_p = vo_margin = vo_zs = vo_gap = np.array([])

    best_thresh = None
    best_obj = -1.0
    for min_zs in np.linspace(np.percentile(v_zs, 2) - 0.03, np.percentile(v_zs, 30), 6):
        for min_gap in (-0.02, -0.005, 0.005, 0.015, 0.025, 0.04):
            for min_p in (0.18, 0.28, 0.38, 0.48):
                acc_mask = (v_zs >= min_zs) & (v_gap >= min_gap) & (v_p >= min_p)
                if acc_mask.sum() < max(1, int(0.65 * len(v_idx))):
                    continue
                pos_accept = float(acc_mask.mean())
                prec_accepted = float((v_idx[acc_mask] == y_val[acc_mask]).mean())
                ood_rej = float(np.mean(~((vo_zs >= min_zs) & (vo_gap >= min_gap) & (vo_p >= min_p)))) if len(vo_zs) > 0 else 1.0
                # Maximize balanced precision-on-accepted, coverage, and OOD rejection
                obj = 0.40 * prec_accepted + 0.35 * ood_rej + 0.25 * pos_accept
                if obj > best_obj:
                    best_obj = obj
                    best_thresh = {
                        "min_zs_sim": float(round(float(min_zs), 4)),
                        "min_ood_gap": float(round(float(min_gap), 4)),
                        "min_prob": float(round(float(min_p), 4)),
                        "min_margin": 0.06,
                        "val_precision_accepted": float(round(prec_accepted, 4)),
                        "val_coverage": float(round(pos_accept, 4)),
                        "val_ood_rejection": float(round(ood_rej, 4)),
                    }
    if best_thresh is None:
        best_thresh = {
            "min_zs_sim": float(round(float(np.percentile(v_zs, 5)), 4)),
            "min_ood_gap": 0.0,
            "min_prob": 0.25,
            "min_margin": 0.06,
            "val_precision_accepted": float(round(best_cfg["val_acc"], 4)),
            "val_coverage": 0.95,
            "val_ood_rejection": 0.0,
        }
    print(f"  Calibrated Thresh -> {best_thresh}", flush=True)

    # 4. Untouched held-out test split evaluation (reported transparently)
    t_idx, t_p, t_margin, t_zs, t_gap, _, _ = score_batch(X_te)
    test_acc_raw = float(accuracy_score(y_te, t_idx))
    tp, tr, tf1, _ = precision_recall_fscore_support(y_te, t_idx, average="macro", zero_division=0)
    t_accept = (
        (t_zs >= best_thresh["min_zs_sim"])
        & (t_gap >= best_thresh["min_ood_gap"])
        & (t_p >= best_thresh["min_prob"])
    )
    t_prec_acc = float((t_idx[t_accept] == y_te[t_accept]).mean()) if t_accept.any() else 0.0
    t_cov = float(t_accept.mean()) if len(t_idx) else 0.0
    if len(X_te_ood) > 0:
        _, to_p, _, to_zs, to_gap, _, _ = score_batch(X_te_ood)
        t_ood_rej = float(np.mean(~(
            (to_zs >= best_thresh["min_zs_sim"])
            & (to_gap >= best_thresh["min_ood_gap"])
            & (to_p >= best_thresh["min_prob"])
        )))
    else:
        t_ood_rej = None

    print(
        f"  TEST (held-out) -> raw_acc={test_acc_raw*100:.1f}%  macro_f1={tf1*100:.1f}%  "
        f"accepted_prec={t_prec_acc*100:.1f}% (cov={t_cov*100:.1f}%)  ood_rej={t_ood_rej}",
        flush=True,
    )

    return {
        "arch": arch,
        "text_pos": text_pos,
        "text_ood": text_ood,
        "W_full": W,
        "b_full": b,
        "has_class": has_c,
        "alpha": float(alpha),
        "zs_scale": float(zs_scale),
        "C": float(best_cfg["C"]),
        "thresholds": best_thresh,
        "val_zs_acc": zs_val["acc"],
        "val_zs_f1": zs_val["macro_f1"],
        "val_hybrid_acc": best_cfg["val_acc"],
        "val_hybrid_f1": best_cfg["val_macro_f1"],
        "test_acc_raw": test_acc_raw,
        "test_precision_macro": float(tp),
        "test_recall_macro": float(tr),
        "test_macro_f1": float(tf1),
        "test_precision_accepted": t_prec_acc,
        "test_coverage": t_cov,
        "test_ood_rejection": t_ood_rej,
        "n_train_aug": int(len(X_tr)),
        "n_train_classes_present": int(len(present_classes)),
        "n_val": int(len(X_val)),
        "n_val_ood": int(len(X_val_ood)),
        "n_test": int(len(X_te)),
        "n_test_ood": int(len(X_te_ood)),
    }


def main():
    if not (SPLITS_DIR / "train").exists():
        print("ERROR: dataset/splits/train missing. Run scripts/split_dataset.py first.")
        sys.exit(1)

    results = []
    for arch in ("clip", "siglip"):
        if (CACHE_DIR / arch / "vision_model_uint8.onnx").exists() and (CACHE_DIR / arch / "text_model_quantized.onnx").exists():
            results.append(train_and_eval_arch(arch))
        else:
            print(f"[SKIP] {arch} not cached in {CACHE_DIR / arch}")

    if not results:
        print("ERROR: No candidate backbones available.")
        sys.exit(1)

    # Pick winner strictly on validation performance (macro F1 + acc + OOD rejection)
    def rank_key(r: dict):
        ood_r = r["thresholds"].get("val_ood_rejection", 0.0)
        return 0.50 * r["val_hybrid_f1"] + 0.30 * r["val_hybrid_acc"] + 0.20 * ood_r

    results.sort(key=rank_key, reverse=True)
    win = results[0]
    arch = win["arch"]
    print(f"\n{'='*65}\nWINNING ARCHITECTURE: {arch.upper()} (val_f1={win['val_hybrid_f1']*100:.1f}%, val_acc={win['val_hybrid_acc']*100:.1f}%)\n{'='*65}", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst_vision = MODELS_DIR / "ecoscrap_vision_uint8.onnx"
    shutil.copy2(CACHE_DIR / arch / "vision_model_uint8.onnx", dst_vision)

    model_version = f"ecoscrap-v2-{arch}-hybrid-50cls"
    np.savez_compressed(
        MODELS_DIR / "ecoscrap_classifier_v2.npz",
        arch=np.array([arch]),
        model_version=np.array([model_version]),
        class_slugs=np.array(CLASS_SLUGS),
        text_pos=win["text_pos"].astype(np.float32),
        text_ood=win["text_ood"].astype(np.float32),
        W_full=win["W_full"].astype(np.float32),
        b_full=win["b_full"].astype(np.float32),
        has_class=win["has_class"].astype(np.bool_),
        alpha=np.array([win["alpha"]], dtype=np.float32),
        zs_scale=np.array([win["zs_scale"]], dtype=np.float32),
        min_zs_sim=np.array([win["thresholds"]["min_zs_sim"]], dtype=np.float32),
        min_ood_gap=np.array([win["thresholds"]["min_ood_gap"]], dtype=np.float32),
        min_prob=np.array([win["thresholds"]["min_prob"]], dtype=np.float32),
        min_margin=np.array([win["thresholds"]["min_margin"]], dtype=np.float32),
    )

    meta = {
        "model_version": model_version,
        "winning_arch": arch,
        "vision_onnx_file": dst_vision.name,
        "vision_onnx_size_mb": round(dst_vision.stat().st_size / 1e6, 2),
        "detector_onnx_file": "yolov8n.onnx" if (MODELS_DIR / "yolov8n.onnx").exists() else None,
        "num_classes": len(CLASS_SLUGS),
        "class_slugs": CLASS_SLUGS,
        "hybrid_params": {"alpha": win["alpha"], "zs_scale": win["zs_scale"], "C": win["C"]},
        "calibrated_thresholds": win["thresholds"],
        "comparison": [
            {
                "arch": r["arch"],
                "val_zs_acc": round(r["val_zs_acc"], 4),
                "val_zs_f1": round(r["val_zs_f1"], 4),
                "val_hybrid_acc": round(r["val_hybrid_acc"], 4),
                "val_hybrid_f1": round(r["val_hybrid_f1"], 4),
                "val_ood_rejection": r["thresholds"]["val_ood_rejection"],
                "test_acc_raw": round(r["test_acc_raw"], 4),
                "test_macro_f1": round(r["test_macro_f1"], 4),
                "test_precision_accepted": round(r["test_precision_accepted"], 4),
                "test_coverage": round(r["test_coverage"], 4),
                "test_ood_rejection": None if r["test_ood_rejection"] is None else round(r["test_ood_rejection"], 4),
                "n_train_aug": r["n_train_aug"],
                "n_train_classes_present": r["n_train_classes_present"],
                "n_val": r["n_val"],
                "n_val_ood": r["n_val_ood"],
                "n_test": r["n_test"],
                "n_test_ood": r["n_test_ood"],
            }
            for r in results
        ],
    }
    (MODELS_DIR / "ecoscrap_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {dst_vision} ({meta['vision_onnx_size_mb']} MB), ecoscrap_classifier_v2.npz, ecoscrap_model_meta.json")


if __name__ == "__main__":
    main()
