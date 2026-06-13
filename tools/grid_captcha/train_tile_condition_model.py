#!/usr/bin/env python3
# coding: utf-8
"""Train a condition-aware binary model for grid tile recognition.

The model predicts whether one tile satisfies the full parsed question rule. It
uses copied tile images plus a compact rule vector exported by
export_tile_condition_dataset.py. The default output is under work/ and should
not be committed.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class ConditionDataset(Dataset):
    def __init__(self, manifest: dict, split: str, transform):
        self.items = [row for row in manifest["items"] if row["split"] == split]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        row = self.items[index]
        image = Image.open(row["exportPath"]).convert("RGB")
        x = self.transform(image)
        rule = torch.tensor(row["ruleVector"], dtype=torch.float32)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, rule, y, row["sampleId"], row["tileNumber"]


class ConditionModel(nn.Module):
    def __init__(self, rule_dim: int):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        feat_dim = base.classifier[0].in_features
        base.classifier = nn.Identity()
        self.image = base
        self.head = nn.Sequential(
            nn.Linear(feat_dim + rule_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x, rule):
        features = self.image(x)
        return self.head(torch.cat([features, rule], dim=1)).squeeze(1)


def metrics(logits, y) -> dict:
    prob = torch.sigmoid(logits)
    pred = (prob >= 0.5).float()
    tp = ((pred == 1) & (y == 1)).sum().item()
    tn = ((pred == 0) & (y == 0)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"acc": acc, "precision": prec, "recall": rec, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def run_epoch(model, loader, opt, device, pos_weight=None) -> dict:
    train = opt is not None
    model.train(train)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0
    all_logits = []
    all_y = []
    for x, rule, y, _, _ in loader:
        x = x.to(device)
        rule = rule.to(device)
        y = y.to(device)
        with torch.set_grad_enabled(train):
            logits = model(x, rule)
            loss = criterion(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        total_loss += loss.item() * y.numel()
        all_logits.append(logits.detach().cpu())
        all_y.append(y.detach().cpu())
    if not all_logits:
        raise ValueError("empty dataset split")
    epoch_logits = torch.cat(all_logits)
    epoch_y = torch.cat(all_y)
    result = metrics(epoch_logits, epoch_y)
    result["loss"] = total_loss / max(1, len(loader.dataset))
    return result


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train condition-aware binary tile model")
    parser.add_argument("dataset")
    parser.add_argument("--out-dir", default="/Users/zest/myworks/AntiCAP/work/grid_tile_recognition/model_v1")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    dataset_root = Path(args.dataset).resolve()
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    dataset_meta = json.loads((dataset_root / "meta.json").read_text(encoding="utf-8"))

    tf_train = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.RandomHorizontalFlip(0.15),
            transforms.ColorJitter(0.08, 0.08, 0.05, 0.02),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tf_val = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_ds = ConditionDataset(manifest, "train", tf_train)
    val_ds = ConditionDataset(manifest, "val", tf_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ConditionModel(dataset_meta["ruleVectorSize"]).to(device)
    pos = sum(r["label"] for r in train_ds.items)
    neg = len(train_ds) - pos
    pos_weight = torch.tensor([neg / max(1, pos)], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    model_meta = {
        "kind": "grid_tile_condition_model",
        "version": "v1",
        "architecture": "mobilenet_v3_small + rule vector binary head",
        "labelSemantics": "binary_tile_satisfies_full_question_rule",
        "dataset": str(dataset_root),
        "image_size": args.image_size,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
        "datasetMeta": dataset_meta,
        "objects": dataset_meta.get("objects", []),
        "colors": dataset_meta.get("colors", []),
        "operators": dataset_meta.get("operators", []),
        "ruleVectorSize": dataset_meta["ruleVectorSize"],
    }
    (out / "model_meta.json").write_text(json.dumps(model_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("device", device, "train", len(train_ds), "val", len(val_ds), "pos_weight", float(pos_weight.item()))
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, opt, device, pos_weight)
        val_metrics = run_epoch(model, val_loader, None, device, pos_weight)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            "epoch %03d train_loss=%.4f train_f1=%.3f val_loss=%.4f val_acc=%.3f val_f1=%.3f p=%.3f r=%.3f"
            % (
                epoch,
                train_metrics["loss"],
                train_metrics["f1"],
                val_metrics["loss"],
                val_metrics["acc"],
                val_metrics["f1"],
                val_metrics["precision"],
                val_metrics["recall"],
            ),
            flush=True,
        )
        if val_metrics["f1"] > best:
            best = val_metrics["f1"]
            torch.save({"state_dict": model.state_dict(), "meta": model_meta, "history": history}, out / "best.pt")

    torch.save({"state_dict": model.state_dict(), "meta": model_meta, "history": history}, out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("saved", out / "best.pt")


if __name__ == "__main__":
    main()
