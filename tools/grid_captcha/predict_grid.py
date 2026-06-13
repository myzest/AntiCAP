#!/usr/bin/env python3
# coding: utf-8
"""Predict 3x3 semantic CAPTCHA tiles with a trained local classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms

from common import build_layout, crop_bbox, load_image, load_layout, parse_bbox
from train_classifier import build_model


def load_classifier(model_path: Path, meta_path: Optional[Path], device: torch.device):
    checkpoint = torch.load(model_path, map_location=device)
    meta = checkpoint.get("meta")
    if meta_path:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta:
        raise SystemExit("missing model meta; pass --meta classes.json")
    model = build_model(meta["model"], len(meta["classes"]), pretrained=False).to(device)
    state = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((int(meta["image_size"]), int(meta["image_size"]))),
        transforms.ToTensor(),
        transforms.Normalize(mean=meta.get("normalize_mean", [0.485, 0.456, 0.406]), std=meta.get("normalize_std", [0.229, 0.224, 0.225])),
    ])
    return model, meta, tf


def predict_tiles(model, meta, tf, tiles: List[Image.Image], device: torch.device) -> List[Tuple[str, float]]:
    batch = torch.stack([tf(tile.convert("RGB")) for tile in tiles]).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(batch), dim=1).detach().cpu()
    classes = meta["classes"]
    out = []
    for row in prob:
        score, idx = torch.max(row, dim=0)
        out.append((classes[int(idx)], float(score)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict selected grid indices")
    parser.add_argument("image", help="full captcha image path/base64, or grid image path/base64")
    parser.add_argument("--model-path", required=True, help="best.pt/last.pt")
    parser.add_argument("--meta", help="classes.json if checkpoint has no meta")
    parser.add_argument("--target", required=True, help="target class name; returns tile indices predicted as this class")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--layout", help="layout JSON")
    parser.add_argument("--grid-bbox", help="manual grid bbox: x,y,w,h; or xyxy:x1,y1,x2,y2")
    parser.add_argument("--question-bbox", help="manual question bbox")
    parser.add_argument("--gap", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    img = load_image(args.image)
    if args.layout:
        layout = load_layout(Path(args.layout).resolve())
    else:
        layout = build_layout(
            img,
            image_path=args.image,
            grid_bbox=parse_bbox(args.grid_bbox) if args.grid_bbox else None,
            question_bbox=parse_bbox(args.question_bbox) if args.question_bbox else None,
            gap=args.gap,
        )
    tiles = [crop_bbox(img, t.bbox) for t in layout.tiles]
    model, meta, tf = load_classifier(Path(args.model_path).resolve(), Path(args.meta).resolve() if args.meta else None, device)
    preds = predict_tiles(model, meta, tf, tiles, device)
    selected = [i + 1 for i, (cls, score) in enumerate(preds) if cls == args.target and score >= args.threshold]
    for i, (cls, score) in enumerate(preds, 1):
        print(f"tile_{i:02d}: {cls} {score:.4f}")
    print("selected:", selected)


if __name__ == "__main__":
    main()
