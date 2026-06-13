#!/usr/bin/env python3
# coding: utf-8
"""Train CRNN-CTC OCR for grid CAPTCHA question_raw.png images."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from question_ocr.crnn import QuestionCRNN, ctc_greedy_decode


class QuestionDataset(Dataset):
    def __init__(self, dataset_root: Path, jsonl_name: str, charset_to_id: Dict[str, int], image_height: int, max_width: int):
        self.dataset_root = dataset_root
        self.rows = []
        path = dataset_root / jsonl_name
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))
        self.charset_to_id = charset_to_id
        self.image_height = image_height
        self.max_width = max_width
        self.to_tensor = transforms.ToTensor()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image = Image.open(self.dataset_root / row["image"]).convert("L")
        ratio = self.image_height / max(1, image.height)
        width = min(self.max_width, max(8, int(round(image.width * ratio))))
        image = image.resize((width, self.image_height), Image.Resampling.LANCZOS)
        tensor = self.to_tensor(image)
        tensor = (tensor - 0.5) / 0.5
        target = [self.charset_to_id[ch] for ch in row["text"]]
        if not target:
            raise ValueError(f"empty OCR target for {row}")
        return tensor, torch.tensor(target, dtype=torch.long), row["text"], row["image"]


def collate_batch(batch):
    images, targets, texts, image_paths = zip(*batch)
    max_w = max(img.shape[-1] for img in images)
    padded = []
    widths = []
    for img in images:
        widths.append(img.shape[-1])
        pad_w = max_w - img.shape[-1]
        if pad_w > 0:
            img = torch.nn.functional.pad(img, (0, pad_w, 0, 0), value=1.0)
        padded.append(img)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat_targets = torch.cat(targets)
    return torch.stack(padded), flat_targets, target_lengths, texts, image_paths, torch.tensor(widths, dtype=torch.long)


def load_charset(dataset_root: Path) -> Tuple[List[str], Dict[str, int]]:
    data = json.loads((dataset_root / "charset.json").read_text(encoding="utf-8"))
    chars = data["chars"]
    if chars[0] != "<blank>":
        raise ValueError("charset.json chars[0] must be <blank>")
    return chars, {ch: idx for idx, ch in enumerate(chars)}


def sequence_lengths(logits: torch.Tensor, batch_size: int) -> torch.Tensor:
    return torch.full((batch_size,), logits.size(0), dtype=torch.long, device=logits.device)


def run_epoch(model, loader, criterion, optimizer, device, charset: List[str], train: bool) -> Tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    total_exact = 0
    total = 0
    for images, targets, target_lengths, texts, _, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        target_lengths = target_lengths.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            log_probs = logits.log_softmax(2)
            input_lengths = sequence_lengths(logits, images.size(0))
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        preds = ctc_greedy_decode(logits, charset)
        total_exact += sum(1 for p, t in zip(preds, texts) if p == t)
        batch = images.size(0)
        total += batch
        total_loss += float(loss.detach().cpu()) * batch
    return total_loss / max(1, total), total_exact / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train grid question OCR CRNN")
    parser.add_argument("dataset", help="dataset root created by export_question_ocr_dataset.py")
    parser.add_argument("--out-dir", default="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/model")
    parser.add_argument("--image-height", type=int, default=48)
    parser.add_argument("--max-width", type=int, default=384)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda/mps")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    charset, charset_to_id = load_charset(dataset_root)
    train_ds = QuestionDataset(dataset_root, "train.jsonl", charset_to_id, args.image_height, args.max_width)
    val_ds = QuestionDataset(dataset_root, "val.jsonl", charset_to_id, args.image_height, args.max_width)
    if len(train_ds) == 0:
        raise SystemExit("train.jsonl is empty; fill questionDescription labels first")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_batch) if len(val_ds) else None

    model = QuestionCRNN(num_classes=len(charset), hidden_size=args.hidden_size).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    meta = {
        "model": "QuestionCRNN",
        "image_height": args.image_height,
        "max_width": args.max_width,
        "hidden_size": args.hidden_size,
        "charset": charset,
        "blank_id": 0,
        "normalize_mean": 0.5,
        "normalize_std": 0.5,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "classes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    best_acc = -1.0
    best_loss = float("inf")
    best_path = out_dir / "best.pt"
    best_loss_path = out_dir / "best_loss.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, charset, train=True)
        if val_loader:
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, charset, train=False)
        else:
            val_loss, val_acc = train_loss, train_acc
        print(f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} train_exact={train_acc:.4f} val_loss={val_loss:.4f} val_exact={val_acc:.4f}")
        checkpoint = {"state_dict": model.state_dict(), "meta": meta}
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(checkpoint, best_path)
            print(f"saved best: {best_path} exact={best_acc:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(checkpoint, best_loss_path)
            print(f"saved best_loss: {best_loss_path} loss={best_loss:.4f}")

    last_path = out_dir / "last.pt"
    torch.save({"state_dict": model.state_dict(), "meta": meta}, last_path)
    print(f"saved last: {last_path}")
    print(f"saved meta: {out_dir / 'classes.json'}")

    if args.export_onnx:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        dummy = torch.randn(1, 1, args.image_height, args.max_width, device=device)
        onnx_path = out_dir / "best.onnx"
        export_kwargs = {
            "input_names": ["images"],
            "output_names": ["logits"],
            "dynamic_axes": {"images": {3: "width"}, "logits": {0: "time"}},
            "opset_version": 12,
            "do_constant_folding": True,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(model, dummy, onnx_path, **export_kwargs)

        import onnx
        onnx_model = onnx.load(str(onnx_path))
        onnx.checker.check_model(onnx_model)

        charset_path = out_dir / "[AntiCAP]-GridQuestion-CharSets.txt"
        charset_path.write_text(json.dumps(meta["charset"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"saved onnx: {onnx_path}")
        print(f"saved charset: {charset_path}")


if __name__ == "__main__":
    main()
