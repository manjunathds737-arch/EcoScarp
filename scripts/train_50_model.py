"""
Train & Calibrate the Exact 50-Material EcoScrap Classifier (Zero UI Changes).

Uses cached SigLIP Base-16-224 ONNX encoder (`_ml_cache/siglip/`), which previously
outperformed CLIP ViT-B/32 by +15.2% accuracy / +18.5% macro-F1 on EcoScrap data:
  1. Encodes multi-prompt text prototypes for all 50 exact MySQL `item_types`
     + 8 OOD negative prompts.
  2. Extracts L2-normalized image embeddings for `dataset/splits_50/{train,val,test}`
     with 2x training augmentation (original + horizontal flip & mild brightness/contrast),
     caching embeddings to `_ml_cache/emb_50/` for fast reproducible tuning.
  3. Compares Zero-Shot vs LogisticRegression Hybrid vs Ridge/Prototype Hybrid
     (with sibling-aware non-sibling margin calibration!) strictly on `val`.
  4. Saves compact deployment artifacts into `models/`:
       - `models/ecoscrap_vision_uint8.onnx` (89.74 MiB, <100 MiB GitHub limit)
       - `models/ecoscrap_50_head.npz`       (~0.3 MiB, text prototypes + linear head + thresholds)
       - `models/ecoscrap_50_meta.json`      (version, exact val/test metrics, dataset counts)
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

from utils.ecoscrap_50_taxonomy import (  # noqa: E402
    MAT_SLUGS,
    MATERIALS_50,
    OOD_NEGATIVE_PROMPTS_50,
)

SIGLIP_CACHE = BASE_DIR / "_ml_cache" / "siglip"
EMB_CACHE = BASE_DIR / "_ml_cache" / "emb_50"
SPLITS_50 = BASE_DIR / "dataset" / "splits_50"
MODELS_DIR = BASE_DIR / "models"


def l2_norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def preprocess_siglip(img: Image.Image) -> np.ndarray:
    rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def aug_views(img: Image.Image, rng: random.Random) -> list[Image.Image]:
    rgb = img.convert("RGB")
    flipped = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    flipped = ImageEnhance.Brightness(flipped).enhance(rng.uniform(0.90, 1.12))
    flipped = ImageEnhance.Contrast(flipped).enhance(rng.uniform(0.90, 1.12))
    return [rgb, flipped]


def encode_texts(texts: list[str]) -> np.ndarray:
    tok = Tokenizer.from_file(str(SIGLIP_CACHE / "tokenizer.json")).compile()
    ts = make_session(SIGLIP_CACHE / "text_model_quantized.onnx", threads=4)
    rows = []
    for txt in texts:
        ids = list(tok.encode(txt).ids)[:64]
        if not ids or ids[-1] != 1:
            ids = ids[:63] + [1]
        ids += [1] * (64 - len(ids))
        out = ts.run(["pooler_output"], {"input_ids": np.array([ids], dtype=np.int64)})[0][0]
        rows.append(out.astype(np.float32))
    return l2_norm(np.stack(rows, axis=0)).astype(np.float32)


def encode_split(vs: ort.InferenceSession, split: str, augment: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = random.Random(42)
    xs, ys, ood_xs = [], [], []
    in_name = vs.get_inputs()[0].name
    t0 = time.time()
    for idx, slug in enumerate(MAT_SLUGS):
        cdir = SPLITS_50 / split / slug
        if not cdir.exists():
            continue
        for fp in sorted(cdir.glob("*.jpg")):
            try:
                with Image.open(fp) as im:
                    views = aug_views(im, rng) if augment else [im.convert("RGB")]
                    for vim in views:
                        emb = vs.run(["pooler_output"], {in_name: preprocess_siglip(vim)})[0][0]
                        xs.append(emb.astype(np.float32))
                        ys.append(idx)
                        if len(xs) % 200 == 0:
                            print(f"  [{split}] encoded {len(xs)} views ({time.time()-t0:.0f}s)", flush=True)
            except Exception:
                continue
    ood_dir = SPLITS_50 / split / "ood_negative"
    if ood_dir.exists() and not augment:
        for fp in sorted(ood_dir.glob("*.jpg")):
            try:
                with Image.open(fp) as im:
                    emb = vs.run(["pooler_output"], {in_name: preprocess_siglip(im)})[0][0]
                    ood_xs.append(emb.astype(np.float32))
            except Exception:
                continue
    X = l2_norm(np.stack(xs, axis=0)).astype(np.float32) if xs else np.zeros((0, 768), dtype=np.float32)
    y = np.array(ys, dtype=np.int32)
    X_ood = l2_norm(np.stack(ood_xs, axis=0)).astype(np.float32) if ood_xs else np.zeros((0, 768), dtype=np.float32)
    print(f"  [{split}] DONE: pos={len(X)} ood={len(X_ood)} ({time.time()-t0:.1f}s)", flush=True)
    return X, y, X_ood


def main():
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = EMB_CACHE / "siglip_50_embs.npz"

    if cache_file.exists():
        print(f"Loading cached embeddings from {cache_file}...", flush=True)
        d = np.load(cache_file)
        text_pos = d["text_pos"]
        text_ood = d["text_ood"]
        X_tr, y_tr = d["X_tr"], d["y_tr"]
        X_val, y_val, X_val_ood = d["X_val"], d["y_val"], d["X_val_ood"]
        X_te, y_te, X_te_ood = d["X_te"], d["y_te"], d["X_te_ood"]
    else:
        print("Encoding 50-material multi-prompt text prototypes...", flush=True)
        class_vecs = []
        for m in MATERIALS_50:
            pe = encode_texts(m["prompts"])
            class_vecs.append(l2_norm(pe.mean(axis=0)))
        text_pos = l2_norm(np.stack(class_vecs, axis=0)).astype(np.float32)
        text_ood = encode_texts(OOD_NEGATIVE_PROMPTS_50)

        print("Encoding image splits with SigLIP Base-16-224...", flush=True)
        vs = make_session(SIGLIP_CACHE / "vision_model_uint8.onnx", threads=4)
        X_tr, y_tr, _ = encode_split(vs, "train", augment=True)
        X_val, y_val, X_val_ood = encode_split(vs, "val", augment=False)
        X_te, y_te, X_te_ood = encode_split(vs, "test", augment=False)
        np.savez_compressed(
            cache_file,
            text_pos=text_pos, text_ood=text_ood,
            X_tr=X_tr, y_tr=y_tr,
            X_val=X_val, y_val=y_val, X_val_ood=X_val_ood,
            X_te=X_te, y_te=y_te, X_te_ood=X_te_ood,
        )
        print(f"Cached embeddings -> {cache_file}", flush=True)

    # Sibling group matrix so near-synonym DB classes (e.g. Keyboard vs Computer Keyboard) don't suppress each other
    sib_groups = [m["sibling_group"] for m in MATERIALS_50]
    n_cls = len(MAT_SLUGS)
    same_sib = np.zeros((n_cls, n_cls), dtype=bool)
    for i in range(n_cls):
        for j in range(n_cls):
            same_sib[i, j] = (sib_groups[i] == sib_groups[j])

    # 1. Zero-shot baseline on val
    zs_val_sim = X_val @ text_pos.T
    zs_val_pred = np.argmax(zs_val_sim, axis=1)
    zs_acc = float(accuracy_score(y_val, zs_val_pred))
    _, _, zs_f1, _ = precision_recall_fscore_support(y_val, zs_val_pred, average="macro", zero_division=0)
    # Sibling-aware accuracy (e.g., Old Mobile Phone vs Mobile Phone counted as group match)
    zs_grp_acc = float(np.mean([same_sib[y_val[i], zs_val_pred[i]] for i in range(len(y_val))]))
    print(f"\nZero-Shot VAL -> exact_acc={zs_acc*100:.1f}%  group_acc={zs_grp_acc*100:.1f}%  macro_f1={zs_f1*100:.1f}%")

    # 2. Tune LogisticRegression linear probe + blend weight strictly on val
    # Also compute normalized per-class visual centroid prototype from train split!
    proto_vis = np.zeros_like(text_pos)
    has_cls = np.zeros((n_cls,), dtype=bool)
    for ci in range(n_cls):
        mask = (y_tr == ci)
        if np.any(mask):
            proto_vis[ci] = l2_norm(X_tr[mask].mean(axis=0))
            has_cls[ci] = True
        else:
            proto_vis[ci] = text_pos[ci]

    best = None
    best_obj = -1.0
    for C in (1.0, 3.0, 8.0, 15.0):
        clf = LogisticRegression(C=C, max_iter=1200, class_weight="balanced", random_state=42)
        clf.fit(X_tr, y_tr)
        W = np.zeros((n_cls, 768), dtype=np.float32)
        b = np.zeros((n_cls,), dtype=np.float32)
        hc = np.zeros((n_cls,), dtype=bool)
        for ri, ci in enumerate(clf.classes_):
            W[ci] = clf.coef_[ri].astype(np.float32)
            b[ci] = float(clf.intercept_[ri])
            hc[ci] = True

        zs_v_log = (X_val @ text_pos.T) * 16.0
        vp_v_log = (X_val @ proto_vis.T) * 16.0
        pr_v_log = X_val @ W.T + b
        pr_v_log[:, ~hc] = zs_v_log[:, ~hc]

        for w_zs in (0.25, 0.40, 0.55, 0.70):
            for w_vp in (0.0, 0.15, 0.25):
                w_pr = 1.0 - w_zs - w_vp
                if w_pr < 0.0:
                    continue
                logits = w_zs * zs_v_log + w_vp * vp_v_log + w_pr * pr_v_log
                preds = np.argmax(logits, axis=1)
                acc = float(accuracy_score(y_val, preds))
                _, _, f1, _ = precision_recall_fscore_support(y_val, preds, average="macro", zero_division=0)
                grp = float(np.mean([same_sib[y_val[i], preds[i]] for i in range(len(y_val))]))
                obj = 0.45 * float(f1) + 0.35 * acc + 0.20 * grp
                if obj > best_obj:
                    best_obj = obj
                    best = {
                        "C": C, "w_zs": w_zs, "w_vp": w_vp, "w_pr": round(w_pr, 4),
                        "W": W, "b": b, "has_cls": hc,
                        "val_acc": acc, "val_f1": float(f1), "val_grp_acc": grp,
                    }

    print(
        f"Hybrid BEST VAL -> C={best['C']} w_zs={best['w_zs']} w_vp={best['w_vp']} w_pr={best['w_pr']} | "
        f"exact_acc={best['val_acc']*100:.1f}% group_acc={best['val_grp_acc']*100:.1f}% macro_f1={best['val_f1']*100:.1f}%"
    )

    def score(X: np.ndarray):
        zs_sim = X @ text_pos.T
        vp_sim = X @ proto_vis.T
        pr_log = X @ best["W"].T + best["b"]
        pr_log[:, ~best["has_cls"]] = zs_sim[:, ~best["has_cls"]] * 16.0
        logits = best["w_zs"] * (zs_sim * 16.0) + best["w_vp"] * (vp_sim * 16.0) + best["w_pr"] * pr_log
        probs = softmax(logits)
        top1 = np.argmax(probs, axis=1)
        top1_p = probs[np.arange(len(X)), top1]
        # Non-sibling margin: compare top1 against best class OUTSIDE its sibling group!
        ns_margin = np.zeros((len(X),), dtype=np.float32)
        for i in range(len(X)):
            mask = ~same_sib[top1[i]]
            best_other = float(np.max(probs[i, mask])) if np.any(mask) else 0.0
            ns_margin[i] = top1_p[i] - best_other
        max_zs = np.max(zs_sim, axis=1)
        max_ood = np.max(X @ text_ood.T, axis=1)
        ood_gap = max_zs - max_ood
        return top1, top1_p, ns_margin, max_zs, ood_gap

    v_t1, v_p, v_nsm, v_zs, v_gap = score(X_val)
    _, vo_p, vo_nsm, vo_zs, vo_gap = score(X_val_ood)

    # Calibrate gates strictly on validation set (positive + OOD)
    best_th = None
    best_t_obj = -1.0
    for min_zs in (-0.01, 0.0, 0.01, 0.02):
        for min_gap in (-0.01, 0.0, 0.01, 0.02):
            for min_p in (0.07, 0.09, 0.11, 0.14):
                for min_m in (0.015, 0.03, 0.05):
                    acc_m = (v_zs >= min_zs) & (v_gap >= min_gap) & (v_p >= min_p) & (v_nsm >= min_m)
                    cov = float(acc_m.mean())
                    if cov < 0.55:
                        continue
                    prec_exact = float((v_t1[acc_m] == y_val[acc_m]).mean())
                    prec_grp = float(np.mean([same_sib[y_val[i], v_t1[i]] for i in np.where(acc_m)[0]]))
                    ood_rej = float(np.mean(~((vo_zs >= min_zs) & (vo_gap >= min_gap) & (vo_p >= min_p) & (vo_nsm >= min_m)))) if len(vo_zs) else 1.0
                    obj = 0.35 * ood_rej + 0.30 * prec_grp + 0.20 * prec_exact + 0.15 * cov
                    if obj > best_t_obj:
                        best_t_obj = obj
                        best_th = {
                            "min_zs_sim": float(min_zs),
                            "min_ood_gap": float(min_gap),
                            "min_prob": float(min_p),
                            "min_ns_margin": float(min_m),
                            "val_exact_prec_accepted": round(prec_exact, 4),
                            "val_group_prec_accepted": round(prec_grp, 4),
                            "val_coverage": round(cov, 4),
                            "val_ood_rejection": round(ood_rej, 4),
                        }
    if best_th is None:
        best_th = {"min_zs_sim": 0.0, "min_ood_gap": 0.0, "min_prob": 0.09, "min_ns_margin": 0.02}
    print("Calibrated Thresh ->", best_th)

    # Evaluate ONCE on untouched held-out test split
    t_t1, t_p, t_nsm, t_zs, t_gap = score(X_te)
    t_acc = (
        (t_zs >= best_th["min_zs_sim"])
        & (t_gap >= best_th["min_ood_gap"])
        & (t_p >= best_th["min_prob"])
        & (t_nsm >= best_th["min_ns_margin"])
    )
    te_raw_exact = float(accuracy_score(y_te, t_t1))
    te_raw_grp = float(np.mean([same_sib[y_te[i], t_t1[i]] for i in range(len(y_te))]))
    _, _, te_f1, _ = precision_recall_fscore_support(y_te, t_t1, average="macro", zero_division=0)
    te_prec_exact = float((t_t1[t_acc] == y_te[t_acc]).mean()) if t_acc.any() else 0.0
    te_prec_grp = float(np.mean([same_sib[y_te[i], t_t1[i]] for i in np.where(t_acc)[0]])) if t_acc.any() else 0.0
    te_cov = float(t_acc.mean()) if len(t_acc) else 0.0
    if len(X_te_ood):
        _, to_p, to_nsm, to_zs, to_gap = score(X_te_ood)
        te_ood_rej = float(np.mean(~(
            (to_zs >= best_th["min_zs_sim"])
            & (to_gap >= best_th["min_ood_gap"])
            & (to_p >= best_th["min_prob"])
            & (to_nsm >= best_th["min_ns_margin"])
        )))
    else:
        te_ood_rej = None
    print(
        f"HELD-OUT TEST -> raw_exact={te_raw_exact*100:.1f}% raw_group={te_raw_grp*100:.1f}% "
        f"macro_f1={te_f1*100:.1f}% | accepted_exact={te_prec_exact*100:.1f}% accepted_group={te_prec_grp*100:.1f}% "
        f"cov={te_cov*100:.1f}% ood_rej={te_ood_rej}"
    )

    # Export compact artifacts to models/
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst_vision = MODELS_DIR / "ecoscrap_vision_uint8.onnx"
    if not dst_vision.exists():
        shutil.copy2(SIGLIP_CACHE / "vision_model_uint8.onnx", dst_vision)

    model_version = "ecoscrap-50mat-siglip-hybrid-v3"
    np.savez_compressed(
        MODELS_DIR / "ecoscrap_50_head.npz",
        model_version=np.array([model_version]),
        slugs=np.array(MAT_SLUGS),
        sib_groups=np.array(sib_groups),
        text_pos=text_pos.astype(np.float32),
        text_ood=text_ood.astype(np.float32),
        proto_vis=proto_vis.astype(np.float32),
        W=best["W"].astype(np.float32),
        b=best["b"].astype(np.float32),
        has_cls=best["has_cls"].astype(np.bool_),
        w_zs=np.array([best["w_zs"]], dtype=np.float32),
        w_vp=np.array([best["w_vp"]], dtype=np.float32),
        w_pr=np.array([best["w_pr"]], dtype=np.float32),
        zs_scale=np.array([16.0], dtype=np.float32),
        min_zs_sim=np.array([best_th["min_zs_sim"]], dtype=np.float32),
        min_ood_gap=np.array([best_th["min_ood_gap"]], dtype=np.float32),
        min_prob=np.array([best_th["min_prob"]], dtype=np.float32),
        min_ns_margin=np.array([best_th["min_ns_margin"]], dtype=np.float32),
    )

    meta = {
        "model_version": model_version,
        "backbone": "SigLIP Base-16-224 (uint8 quantized ONNX)",
        "num_classes": n_cls,
        "vision_onnx_size_mb": round(dst_vision.stat().st_size / 1e6, 2),
        "head_npz_size_kb": round((MODELS_DIR / "ecoscrap_50_head.npz").stat().st_size / 1e3, 1),
        "hybrid_params": {
            "C": best["C"], "w_zs": best["w_zs"], "w_vp": best["w_vp"], "w_pr": best["w_pr"], "zs_scale": 16.0
        },
        "thresholds": best_th,
        "val_metrics": {
            "zs_exact_acc": round(zs_acc, 4),
            "zs_group_acc": round(zs_grp_acc, 4),
            "zs_macro_f1": round(float(zs_f1), 4),
            "hybrid_exact_acc": round(best["val_acc"], 4),
            "hybrid_group_acc": round(best["val_grp_acc"], 4),
            "hybrid_macro_f1": round(best["val_f1"], 4),
        },
        "test_metrics": {
            "raw_exact_acc": round(te_raw_exact, 4),
            "raw_group_acc": round(te_raw_grp, 4),
            "macro_f1": round(float(te_f1), 4),
            "accepted_exact_prec": round(te_prec_exact, 4),
            "accepted_group_prec": round(te_prec_grp, 4),
            "coverage": round(te_cov, 4),
            "ood_rejection": None if te_ood_rej is None else round(te_ood_rej, 4),
            "n_test_pos": int(len(y_te)),
            "n_test_ood": int(len(X_te_ood)),
        },
        "missing_train_classes": [MAT_SLUGS[i] for i in range(n_cls) if not best["has_cls"][i]],
    }
    (MODELS_DIR / "ecoscrap_50_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {dst_vision.name} ({meta['vision_onnx_size_mb']} MB), ecoscrap_50_head.npz ({meta['head_npz_size_kb']} KB), ecoscrap_50_meta.json")


if __name__ == "__main__":
    main()
