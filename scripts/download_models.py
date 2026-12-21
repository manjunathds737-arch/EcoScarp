"""
Download ONNX Vision-Language Encoders & YOLOv8n Object Detector for EcoScrap.

Downloads:
  1. Xenova/siglip-base-patch16-224:
       - vision_model_uint8.onnx -> _ml_cache/siglip/vision_model_uint8.onnx (~94 MB)
       - text_model_quantized.onnx, tokenizer.json, config.json -> _ml_cache/siglip/
  2. Xenova/clip-vit-base-patch32:
       - vision_model_uint8.onnx -> _ml_cache/clip/vision_model_uint8.onnx (~89 MB)
       - text_model_quantized.onnx, tokenizer.json, config.json -> _ml_cache/clip/
  3. Kalray/yolov8n:
       - yolov8n.optimized.onnx -> models/yolov8n.onnx (~12.7 MB)

Only the winning vision model (<95 MB) + tiny precomputed embeddings (.npz) +
yolov8n.onnx (~12.7 MB) are promoted into models/ so GitHub/Render limits are respected.
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "_ml_cache"
MODELS_DIR = BASE_DIR / "models"

DOWNLOADS = [
    # SigLIP Base-16-224 (calibrated sigmoid vision-language encoder)
    ("https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/onnx/vision_model_uint8.onnx",
     CACHE_DIR / "siglip" / "vision_model_uint8.onnx"),
    ("https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/onnx/text_model_quantized.onnx",
     CACHE_DIR / "siglip" / "text_model_quantized.onnx"),
    ("https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/tokenizer.json",
     CACHE_DIR / "siglip" / "tokenizer.json"),
    ("https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/config.json",
     CACHE_DIR / "siglip" / "config.json"),
    ("https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/main/preprocessor_config.json",
     CACHE_DIR / "siglip" / "preprocessor_config.json"),

    # CLIP ViT-B/32 (comparison baseline)
    ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_uint8.onnx",
     CACHE_DIR / "clip" / "vision_model_uint8.onnx"),
    ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx",
     CACHE_DIR / "clip" / "text_model_quantized.onnx"),
    ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json",
     CACHE_DIR / "clip" / "tokenizer.json"),
    ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/config.json",
     CACHE_DIR / "clip" / "config.json"),
    ("https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/preprocessor_config.json",
     CACHE_DIR / "clip" / "preprocessor_config.json"),

    # Genuine object detector: YOLOv8n ONNX (COCO 80-class bounding boxes)
    ("https://huggingface.co/Kalray/yolov8n/resolve/main/yolov8n.optimized.onnx",
     MODELS_DIR / "yolov8n.onnx"),
]


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [SKIP] {dest.relative_to(BASE_DIR)} ({dest.stat().st_size/1e6:.2f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [GET ] {dest.relative_to(BASE_DIR)} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "EcoScrapModelDownloader/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    tmp.replace(dest)
    print(f"  [DONE] {dest.relative_to(BASE_DIR)} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    for url, dest in DOWNLOADS:
        if only and only not in str(dest).lower():
            continue
        download(url, dest)
    print("All requested downloads complete.")


if __name__ == "__main__":
    main()
