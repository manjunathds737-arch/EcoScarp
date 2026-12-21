"""
Genuine YOLOv8n ONNX Object Detector (Kalray/yolov8n DFL 3-head output).

Decodes raw DFL distribution feature maps ([1,144,80,80], [1,144,40,40], [1,144,20,20])
into real bounding boxes [x1, y1, x2, y2] in original image pixel coordinates,
with Non-Maximum Suppression (NMS).

Note: YOLOv8n is pretrained on COCO (80 general object classes) and is used solely
to localize distinct physical objects in multi-object/mixed-waste photographs.
EcoScrap-specific classification of each localized crop is performed separately
by the EcoScrap v2 Vision Classifier.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

logger = logging.getLogger(__name__)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# Skip broad background/surface regions as standalone scrap boxes
_IGNORED_BG_CLASSES = {"dining table", "bed", "couch", "bench"}

_yolo_sess = None
_yolo_loaded = False
_YOLO_LOCK = threading.Lock()
_STRIDES = (8, 16, 32)
_REG_MAX = 16
_BINS = np.arange(_REG_MAX, dtype=np.float32)


def _get_yolo_session(model_path: Path):
    global _yolo_sess, _yolo_loaded
    if _yolo_loaded:
        return _yolo_sess
    with _YOLO_LOCK:
        if _yolo_loaded:
            return _yolo_sess
        _yolo_loaded = True
        if not model_path.exists():
            return None
        try:
            opts = ort.SessionOptions()
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = False
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _yolo_sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            logger.info("YOLOv8n ONNX detector loaded from %s", model_path.name)
        except Exception as exc:
            logger.warning("Failed to load YOLOv8n detector: %s", exc)
            _yolo_sess = None
    return _yolo_sess


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _letterbox_640(img: Image.Image) -> tuple[np.ndarray, float, int, int]:
    w, h = img.size
    scale = min(640.0 / w, 640.0 / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    pad_x = (640 - nw) // 2
    pad_y = (640 - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]
    return arr, scale, pad_x, pad_y


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def detect_objects(
    img: Image.Image,
    model_path: Path,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    max_det: int = 8,
) -> list[dict]:
    """
    Run YOLOv8n object detection on a PIL image.

    Returns list of dicts sorted by confidence descending:
      {"bbox": [x1, y1, x2, y2], "coco_label": str, "det_score": float}
    """
    sess = _get_yolo_session(model_path)
    if sess is None:
        return []

    orig_w, orig_h = img.size
    if orig_w < 48 or orig_h < 48:
        return []

    tens, scale, pad_x, pad_y = _letterbox_640(img)
    in_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {in_name: tens})

    boxes_xyxy: list[tuple[int, int, int, int]] = []
    scores: list[float] = []
    cls_ids: list[int] = []

    for feat_map, stride in zip(outputs, _STRIDES):
        # feat_map: [1, 144, H, W] -> [H*W, 144]
        if feat_map.ndim != 4 or feat_map.shape[1] != 144:
            continue
        _, _, fh, fw = feat_map.shape
        pred = feat_map[0].reshape(144, -1).T  # [N, 144]
        cls_logits = pred[:, 64:]  # [N, 80]
        cls_probs = _sigmoid(cls_logits)
        best_cid = np.argmax(cls_probs, axis=1)
        best_prob = cls_probs[np.arange(len(pred)), best_cid]

        keep_idx = np.where(best_prob >= conf_thresh)[0]
        if keep_idx.size == 0:
            continue

        # Decode DFL distributions only for confident anchor cells (fast!)
        dfl = pred[keep_idx, :64].reshape(-1, 4, _REG_MAX)
        dfl_max = np.max(dfl, axis=2, keepdims=True)
        dfl_exp = np.exp(dfl - dfl_max)
        dfl_prob = dfl_exp / np.maximum(np.sum(dfl_exp, axis=2, keepdims=True), 1e-12)
        ltrb = np.sum(dfl_prob * _BINS, axis=2) * stride  # [K, 4]

        gy = (keep_idx // fw).astype(np.float32) + 0.5
        gx = (keep_idx % fw).astype(np.float32) + 0.5
        cx = gx * stride
        cy = gy * stride

        x1 = (cx - ltrb[:, 0] - pad_x) / scale
        y1 = (cy - ltrb[:, 1] - pad_y) / scale
        x2 = (cx + ltrb[:, 2] - pad_x) / scale
        y2 = (cy + ltrb[:, 3] - pad_y) / scale

        for i in range(len(keep_idx)):
            cid = int(best_cid[keep_idx[i]])
            label = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}"
            if label in _IGNORED_BG_CLASSES:
                continue
            bx1 = max(0, min(orig_w - 1, int(round(float(x1[i])))))
            by1 = max(0, min(orig_h - 1, int(round(float(y1[i])))))
            bx2 = max(bx1 + 1, min(orig_w, int(round(float(x2[i])))))
            by2 = max(by1 + 1, min(orig_h, int(round(float(y2[i])))))
            area_frac = ((bx2 - bx1) * (by2 - by1)) / float(orig_w * orig_h)
            if area_frac < 0.03:
                continue
            boxes_xyxy.append((bx1, by1, bx2, by2))
            scores.append(float(best_prob[keep_idx[i]]))
            cls_ids.append(cid)

    if not boxes_xyxy:
        return []

    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: list[dict] = []
    for idx in order:
        box = boxes_xyxy[idx]
        if any(_iou(box, k["bbox"]) > iou_thresh for k in kept):
            continue
        kept.append({
            "bbox": list(box),
            "coco_label": COCO_CLASSES[cls_ids[idx]] if cls_ids[idx] < len(COCO_CLASSES) else "object",
            "det_score": round(scores[idx], 4),
        })
        if len(kept) >= max_det:
            break

    return kept
