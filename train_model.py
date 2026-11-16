"""
AI Model Training & Transfer Learning Pipeline for Universal E-Waste & Scrap Recognition.
Supports training and fine-tuning MobileNetV2 on custom e-waste datasets with ONNX export.

Recommended Open-Source Datasets:
  1. TACO (Trash Annotations in Context) – CC-BY 4.0:
     URL: http://tacodataset.org / https://github.com/pedropro/TACO
     Contains real-world images of waste, plastics, metals, and packaging.
  2. TrashNet (Stanford / MindSearch):
     Contains 2,527 images covering Glass, Paper, Cardboard, Plastic, Metal, and Trash.
     URL: https://github.com/garythung/trashnet
  3. Kaggle E-Waste Detection & Classification Dataset:
     Contains over 5,000 photos of circuit boards, motherboards, mobile phones, laptops, and cables.
  4. RealWorldWaste Dataset:
     Covers 8 core material classes with diverse lighting and complex backgrounds.

Dataset Directory Organization:
  dataset/
    train/
      electronic_waste/     (Laptops, motherboards, phones, circuit boards, cables)
      metal_scrap/          (Copper, aluminium, steel, brass, iron scrap)
      plastic/              (PET bottles, HDPE containers, ABS casings, packaging)
      paper_cardboard/      (Corrugated boxes, office paper, newspapers)
      glass/                (Bottles, containers, window scrap)
      other_materials/      (Rubber tyres, textiles, pallets)
      special_handling/     (Swollen batteries, hazardous components)
    val/
      ... (Same subfolders with 15-20% split)

Usage:
  python train_model.py --dataset_dir path/to/dataset --epochs 20 --export_onnx
"""

import os
import argparse
from pathlib import Path

TAXONOMY_CLASSES = [
    "electronic_waste",
    "metal_scrap",
    "plastic",
    "paper_cardboard",
    "glass",
    "other_materials",
    "special_handling"
]


def train(dataset_dir: str, epochs: int = 15, batch_size: int = 32, output_model: str = "models/ewaste_custom.onnx"):
    print("=" * 70)
    print("EcoScrap Universal AI Training & Transfer Learning Engine")
    print("=" * 70)

    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"\n[INFO] Dataset directory '{dataset_dir}' does not exist.")
        print("To train a custom fine-tuned model, prepare your dataset structure:")
        print("  dataset/")
        print("    train/")
        for c in TAXONOMY_CLASSES:
            print(f"      {c}/")
        print("    val/")
        for c in TAXONOMY_CLASSES:
            print(f"      {c}/")
        print("\nOpen Datasets to download:")
        print("  - TrashNet: https://github.com/garythung/trashnet")
        print("  - TACO: http://tacodataset.org/")
        print("  - Kaggle E-Waste: https://www.kaggle.com/datasets/asdasdasasdas/e-waste-dataset")
        print("\nCurrently, EcoScrap uses the pretrained ONNX MobileNetV2 Deep Vision Engine")
        print("located at 'models/mobilenetv2-7.onnx' which operates out-of-the-box.")
        return

    # If PyTorch / torchvision is installed, run PyTorch training
    try:
        import torch
        import torch.nn as nn
        import torchvision
        from torchvision import datasets, models, transforms

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Training on device: {device}")

        data_transforms = {
            'train': transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'val': transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
        }

        train_dir = dataset_path / "train"
        val_dir = dataset_path / "val"
        train_dataset = datasets.ImageFolder(train_dir, data_transforms['train'])
        val_dataset = datasets.ImageFolder(val_dir, data_transforms['val'])

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # Freeze base
        for param in model.features.parameters():
            param.requires_grad = False

        # Custom classification head
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, len(TAXONOMY_CLASSES))
        )
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)

        print(f"\nCommencing training for {epochs} epochs...")
        for epoch in range(epochs):
            model.train()
            running_loss, running_corrects = 0.0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(train_dataset)
            epoch_acc = running_corrects.double() / len(train_dataset)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # Export to ONNX
        model.eval()
        dummy_input = torch.randn(1, 3, 224, 224, device=device)
        os.makedirs(os.path.dirname(output_model), exist_ok=True)
        torch.onnx.export(
            model, dummy_input, output_model,
            input_names=['data'], output_names=['output'],
            dynamic_axes={'data': {0: 'batch'}, 'output': {0: 'batch'}}
        )
        print(f"\n[SUCCESS] Model successfully trained and exported to ONNX format: {output_model}")
        return

    except ImportError:
        pass

    # If TensorFlow is available, run TensorFlow training
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.preprocessing.image import ImageDataGenerator

        print("Training using TensorFlow / Keras pipeline...")
        train_dir = dataset_path / "train"
        val_dir = dataset_path / "val"
        train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
        val_datagen = ImageDataGenerator(rescale=1./255)

        train_gen = train_datagen.flow_from_directory(
            str(train_dir), target_size=(224, 224), batch_size=batch_size, class_mode='categorical'
        )
        val_gen = val_datagen.flow_from_directory(
            str(val_dir), target_size=(224, 224), batch_size=batch_size, class_mode='categorical'
        )

        base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base_model.trainable = False

        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dense(len(TAXONOMY_CLASSES), activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(train_gen, validation_data=val_gen, epochs=epochs)
        keras_path = str(output_model).replace('.onnx', '.keras')
        model.save(keras_path)
        print(f"[SUCCESS] Model saved to {keras_path}")
        return
    except ImportError:
        print("[NOTE] Neither PyTorch nor TensorFlow is installed in this environment.")
        print("EcoScrap uses the lightweight, pre-compiled ONNX Runtime engine with")
        print("'models/mobilenetv2-7.onnx' for fast CPU inference without training overhead.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train custom e-waste recognition model")
    parser.add_argument('--dataset_dir', type=str, default='dataset', help="Path to image dataset directory")
    parser.add_argument('--epochs', type=int, default=15, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=32, help="Batch size")
    parser.add_argument('--output', type=str, default='models/ewaste_custom.onnx', help="Output model path")
    args = parser.parse_args()

    train(args.dataset_dir, epochs=args.epochs, batch_size=args.batch_size, output_model=args.output)
