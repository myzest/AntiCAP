#!/usr/bin/env python3
# coding: utf-8
"""Slice raw grid CAPTCHA images into question crop + 9 tile images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import build_layout, crop_bbox, iter_images, load_image, load_layout, parse_bbox, save_layout


def slice_one(image_path: Path, out_dir: Path, args) -> Path:
    img = load_image(str(image_path))
    if args.layout:
        layout = load_layout(Path(args.layout))
    else:
        layout = build_layout(
            img,
            image_path=str(image_path.resolve()),
            grid_bbox=parse_bbox(args.grid_bbox) if args.grid_bbox else None,
            question_bbox=parse_bbox(args.question_bbox) if args.question_bbox else None,
            rows=args.rows,
            cols=args.cols,
            gap=args.gap,
        )

    stem = args.prefix or image_path.stem
    sample_dir = out_dir / stem
    sample_dir.mkdir(parents=True, exist_ok=True)
    save_layout(layout, sample_dir / "layout.json")
    crop_bbox(img, layout.question_bbox).save(sample_dir / "question.png")
    for tile in layout.tiles:
        crop_bbox(img, tile.bbox).save(sample_dir / f"tile_{tile.index:02d}.png")
    return sample_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice 3x3 grid CAPTCHA image(s)")
    parser.add_argument("input", help="image file or directory")
    parser.add_argument("--out-dir", default="grid_tiles", help="output directory")
    parser.add_argument("--layout", help="layout JSON for a single image")
    parser.add_argument("--grid-bbox", help="manual grid bbox: x,y,w,h; or xyxy:x1,y1,x2,y2")
    parser.add_argument("--question-bbox", help="manual question bbox: x,y,w,h; or xyxy:x1,y1,x2,y2")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--gap", type=int, default=0)
    parser.add_argument("--prefix", help="custom output sample name; only for single image")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    paths = list(iter_images(input_path))
    if args.layout and len(paths) != 1:
        raise SystemExit("--layout only supports a single input image")
    if args.prefix and len(paths) != 1:
        raise SystemExit("--prefix only supports a single input image")
    if not paths:
        raise SystemExit(f"no images found: {input_path}")

    for p in paths:
        sample_dir = slice_one(p, out_dir, args)
        print(f"sliced: {p} -> {sample_dir}")


if __name__ == "__main__":
    main()
