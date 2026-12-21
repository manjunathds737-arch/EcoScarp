"""
EcoScrap v2 AI Training & Transfer Learning Pipeline (50 Dedicated Classes).

Supports TWO training modes:
  1. --mode hybrid (default, CPU-ready — runs immediately with onnxruntime + scikit-learn):
       Extracts L2-normalized vision embeddings from SigLIP Base-16-224 and CLIP ViT-B/32,
       applies label-preserving augmentation on the 70% training split, trains a
       class-balanced regularized Logistic Regression linear probe blended with
       multi-prompt text prototypes, calibrates OOD/uncertainty rejection thresholds
       on the 15% validation split, benchmarks on the untouched 15% test split, and
       exports the winning quantized ONNX vision model + classifier head to models/.

  2. --mode finetune (PyTorch end-to-end transfer learning for GPU/Colab 300-500 img/class):
       Fine-tunes EfficientNet-B0, MobileNetV3-Large, or ResNet18 across all 50 EcoScrap
       classes with augmentation, class-weighted loss, validation early-stopping,
       model versioning, and ONNX export.

Usage:
  python train_model.py --mode hybrid
  python train_model.py --mode finetune --arch efficientnet_b0 --dataset_dir dataset/splits --epochs 25 --export_onnx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from utils.ecoscrap_taxonomy import CLASS_SLUGS  # noqa: E402


def run_hybrid_pipeline():
    from scripts.build_and_train import main as build_main
    build_main()


def run_pytorch_finetune(
    dataset_dir: str,
    arch: str = "efficientnet_b0",
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 3e-4,
    output_model: str = "models/ecoscrap_finetuned_50cls.onnx",
):
    dataset_path = Path(dataset_dir)
    train_dir = dataset_path / "train"
    val_dir = dataset_path / "val"
    if not train_dir.exists() or not val_dir.exists():
        print(f"[ERROR] Expected '{train_dir}' and '{val_dir}'. Run scripts/split_dataset.py first.")
        sys.exit(1)

    try:
        import torch
        import torch.nn as nn
        from torchvision import datasets, models, transforms
        from torch.utils.data import DataLoader
    except ImportError:
        print("[ERROR] PyTorch/torchvision not installed in this CPU environment.")
        print("Use '--mode hybrid' locally, or run '--mode finetune' on a GPU machine / Google Colab.")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning {arch} on {device} using {dataset_path}")

    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }

    train_ds = datasets.ImageFolder(train_dir, data_transforms["train"])
    val_ds = datasets.ImageFolder(val_dir, data_transforms["val"])
    num_classes = len(train_ds.classes)

    # Inverse-frequency class balancing
    counts = [0] * num_classes
    for _, y in train_ds.samples:
        counts[y] += 1
    total = sum(counts)
    weights = torch.tensor(
        [total / max(1, num_classes * c) for c in counts], dtype=torch.float32, device=device
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        arch = "efficientnet_b0"
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_state = None
    for epoch in range(epochs):
        model.train()
        tr_loss = tr_ok = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(x)
            tr_ok += int((logits.argmax(1) == y).sum().item())
        scheduler.step()

        model.eval()
        va_ok = va_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                va_loss += criterion(logits, y).item() * len(x)
                va_ok += int((logits.argmax(1) == y).sum().item())
        tr_acc = tr_ok / max(1, len(train_ds))
        va_acc = va_ok / max(1, len(val_ds))
        print(f"Epoch {epoch+1:02d}/{epochs} | train_loss={tr_loss/len(train_ds):.4f} acc={tr_acc:.4f} | val_loss={va_loss/len(val_ds):.4f} acc={va_acc:.4f}")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    out_path = Path(output_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path.with_suffix(".pt"))

    class_map_path = out_path.with_suffix(".classes.json")
    class_map_path.write_text(json.dumps({
        "model_version": f"ecoscrap-ft-{arch}-{num_classes}cls",
        "arch": arch,
        "classes": train_ds.classes,
        "best_val_acc": round(best_val_acc, 4),
    }, indent=2), encoding="utf-8")

    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"[DONE] Saved PyTorch weights, class map, and ONNX export to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EcoScrap v2 AI Training Pipeline")
    parser.add_argument("--mode", choices=["hybrid", "finetune"], default="hybrid")
    parser.add_argument("--arch", choices=["efficientnet_b0", "mobilenet_v3_large", "resnet18"], default="efficientnet_b0")
    parser.add_argument("--dataset_dir", type=str, default="dataset/splits")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output", type=str, default="models/ecoscrap_finetuned_50cls.onnx")
    args = parser.parse_args()

    if args.mode == "hybrid":
        run_hybrid_pipeline()
    else:
        run_pytorch_finetune(
            dataset_dir=args.dataset_dir,
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            output_model=args.output,
        )
