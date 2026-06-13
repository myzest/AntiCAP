#!/usr/bin/env python3
# coding: utf-8
"""Predict question text using a small-sample similarity index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def fingerprint(image_path: Path, width: int, height: int) -> np.ndarray:
    image = Image.open(image_path).convert("L").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
    return arr.reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict question text using similarity index")
    parser.add_argument("image")
    parser.add_argument("--index", default="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/question_index.json")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    width, height = int(index["width"]), int(index["height"])
    query = fingerprint(Path(args.image), width, height)
    qn = np.linalg.norm(query) + 1e-6
    candidates = []
    for item in index["items"]:
        vec = np.array(item["fingerprint"], dtype=np.float32)
        score = float(np.dot(query, vec) / (qn * (np.linalg.norm(vec) + 1e-6)))
        candidates.append({
            "text": item["text"],
            "score": round(score, 6),
            "sampleId": item["sampleId"],
            "image": item["image"],
        })
    candidates.sort(key=lambda x: x["score"], reverse=True)
    print(json.dumps({
        "text": candidates[0]["text"] if candidates else "",
        "score": candidates[0]["score"] if candidates else 0,
        "matches": candidates[:args.top_k],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
