#!/usr/bin/env python3
# coding: utf-8
"""Build a small-sample image-similarity OCR index for question_raw.png.

This is a practical fallback when CRNN training data is still small. It stores
human-labeled question images and predicts text by normalized template/feature
similarity. No labels are invented.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_question_image(output_root: Path, label: dict) -> Optional[Path]:
    rel = label.get("questionRawImage") or ""
    if rel and (output_root / rel).exists():
        return output_root / rel
    sample_id = label.get("sampleId")
    if sample_id:
        p = output_root / "images" / sample_id / "question_raw.png"
        if p.exists():
            return p
    return None


def fingerprint(image_path: Path, width: int, height: int) -> list:
    image = Image.open(image_path).convert("L").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    # Normalize away global color/background differences.
    arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
    return arr.reshape(-1).astype(float).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build question OCR similarity index")
    parser.add_argument("--collector-output", default="/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output")
    parser.add_argument("--out", default="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/question_index.json")
    parser.add_argument("--label-field", default="questionDescription")
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--height", type=int, default=32)
    args = parser.parse_args()

    output_root = Path(args.collector_output).resolve()
    rows = []
    skipped = 0
    for label_path in sorted((output_root / "labels").glob("grid_*.json")):
        label = read_json(label_path)
        text = str(label.get(args.label_field) or "").strip()
        image = resolve_question_image(output_root, label)
        if not text or image is None:
            skipped += 1
            continue
        rows.append({
            "sampleId": label.get("sampleId") or label_path.stem,
            "text": text,
            "image": str(image),
            "sourceLabelJson": str(label_path),
            "fingerprint": fingerprint(image, args.width, args.height),
        })

    if not rows:
        raise SystemExit("no labeled question images found")
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "kind": "grid_question_similarity_index",
        "width": args.width,
        "height": args.height,
        "items": rows,
        "skipped": skipped,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"items: {len(rows)}")
    print(f"skipped: {skipped}")
    print(f"out: {out}")


if __name__ == "__main__":
    main()
