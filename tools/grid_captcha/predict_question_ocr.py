#!/usr/bin/env python3
# coding: utf-8
"""Predict text from a grid CAPTCHA question image using trained CRNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from question_ocr.crnn import QuestionCRNN, ctc_greedy_decode


def load_model(model_path: Path, device: torch.device):
    checkpoint = torch.load(model_path, map_location=device)
    meta = checkpoint["meta"]
    model = QuestionCRNN(num_classes=len(meta["charset"]), hidden_size=int(meta.get("hidden_size", 128))).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, meta


def preprocess(image_path: Path, meta: dict) -> torch.Tensor:
    image = Image.open(image_path).convert("L")
    image_height = int(meta.get("image_height", 48))
    max_width = int(meta.get("max_width", 384))
    ratio = image_height / max(1, image.height)
    width = min(max_width, max(8, int(round(image.width * ratio))))
    image = image.resize((width, image_height), Image.Resampling.LANCZOS)
    tensor = transforms.ToTensor()(image)
    tensor = (tensor - 0.5) / 0.5
    return tensor.unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict grid question OCR")
    parser.add_argument("image", help="question_raw.png or another question image")
    parser.add_argument("--model-path", required=True, help="trained best.pt")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda/mps")
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    model, meta = load_model(Path(args.model_path).resolve(), device)
    image = preprocess(Path(args.image).resolve(), meta).to(device)
    with torch.no_grad():
        logits = model(image)
    text = ctc_greedy_decode(logits, meta["charset"], blank_id=int(meta.get("blank_id", 0)))[0]
    print(json.dumps({"text": text, "image": str(Path(args.image).resolve()), "model": str(Path(args.model_path).resolve())}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
