#!/usr/bin/env python3
# coding: utf-8
"""Analyze a semantic 3x3 grid CAPTCHA image and emit layout JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import build_layout, draw_layout, load_image, parse_bbox, save_layout


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 3x3 grid CAPTCHA layout")
    parser.add_argument("image", help="image file path or base64 string")
    parser.add_argument("--grid-bbox", help="manual grid bbox: x,y,w,h; or xyxy:x1,y1,x2,y2")
    parser.add_argument("--question-bbox", help="manual question bbox: x,y,w,h; or xyxy:x1,y1,x2,y2")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--gap", type=int, default=0, help="pixel gap between tiles inside grid bbox")
    parser.add_argument("--out", default="layout.json", help="output layout JSON path")
    parser.add_argument("--annotated", default="layout_annotated.png", help="output annotated preview path")
    args = parser.parse_args()

    img = load_image(args.image)
    layout = build_layout(
        img,
        image_path=args.image if Path(args.image).exists() else "<base64>",
        grid_bbox=parse_bbox(args.grid_bbox) if args.grid_bbox else None,
        question_bbox=parse_bbox(args.question_bbox) if args.question_bbox else None,
        rows=args.rows,
        cols=args.cols,
        gap=args.gap,
    )

    out = Path(args.out).resolve()
    annotated = Path(args.annotated).resolve()
    save_layout(layout, out)
    annotated.parent.mkdir(parents=True, exist_ok=True)
    draw_layout(img, layout).save(annotated)

    print(f"image_size: {layout.image_size[0]}x{layout.image_size[1]}")
    print(f"method: {layout.method}")
    print(f"question_bbox: {layout.question_bbox}")
    print(f"grid_bbox: {layout.grid_bbox}")
    for tile in layout.tiles:
        print(f"tile_{tile.index:02d}: {tile.bbox}")
    print(f"saved_layout: {out}")
    print(f"saved_annotated: {annotated}")


if __name__ == "__main__":
    main()
