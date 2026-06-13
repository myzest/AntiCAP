#!/usr/bin/env python3
# coding: utf-8
"""Train a lightweight ImageFolder classifier for 3x3 semantic CAPTCHA tiles."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    name = name.lower()
    weights = None
    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"unsupported model: {name}")


def get_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.2),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> Tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        batch = labels.size(0)
        total_loss += float(loss.detach().cpu()) * batch
        total_correct += int((logits.argmax(1) == labels).sum().detach().cpu())
        total += batch
    return total_loss / max(1, total), total_correct / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tile classifier")
    parser.add_argument("dataset", help="ImageFolder root containing train/ and val/")
    parser.add_argument("--out-dir", default="grid_model", help="output model directory")
    parser.add_argument("--model", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "mobilenet_v3_large", "resnet18", "efficientnet_b0"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true", help="use ImageNet pretrained weights if available; may download via torchvision")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda/mps")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    train_tf, val_tf = get_transforms(args.image_size)
    train_ds = datasets.ImageFolder(dataset_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(dataset_root / "val", transform=val_tf) if (dataset_root / "val").exists() else None
    if len(train_ds.classes) < 2:
        raise SystemExit("need at least 2 classes under dataset/train")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers) if val_ds else None

    model = build_model(args.model, len(train_ds.classes), pretrained=args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    meta: Dict = {
        "model": args.model,
        "image_size": args.image_size,
        "classes": train_ds.classes,
        "class_to_idx": train_ds.class_to_idx,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "classes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    best_acc = -1.0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        if val_loader:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        else:
            val_loss, val_acc = train_loss, train_acc
        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "meta": meta}, best_path)
            print(f"saved best: {best_path} acc={best_acc:.4f}")

    final_path = out_dir / "last.pt"
    torch.save({"state_dict": model.state_dict(), "meta": meta}, final_path)
    print(f"saved last: {final_path}")
    print(f"saved meta: {out_dir / 'classes.json'}")

    if args.export_onnx:
        try:
            import onnx  # noqa: F401
        except Exception:
            raise SystemExit("export-onnx requires package 'onnx': pip install onnx")
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        dummy = torch.randn(1, 3, args.image_size, args.image_size, device=device)
        onnx_path = out_dir / "best.onnx"
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=12,
        )
        print(f"saved onnx: {onnx_path}")


if __name__ == "__main__":
    main()
