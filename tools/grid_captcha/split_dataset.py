#!/usr/bin/env python3
# coding: utf-8
"""Split dataset_raw/class/*.png into ImageFolder train/val structure."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from common import iter_images


def main() -> None:
    parser = argparse.ArgumentParser(description="Split labeled dataset into train/val")
    parser.add_argument("raw_dir", help="dataset_raw/class_name/images")
    parser.add_argument("--out-dir", default="dataset", help="output ImageFolder root")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--copy", action="store_true", help="copy files; default copies to preserve raw labels")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    random.seed(args.seed)
    classes = [p for p in sorted(raw_dir.iterdir()) if p.is_dir()]
    if not classes:
        raise SystemExit(f"no class dirs found: {raw_dir}")

    for cls_dir in classes:
        images = list(iter_images(cls_dir))
        random.shuffle(images)
        val_count = max(1, int(round(len(images) * args.val_ratio))) if len(images) > 1 else 0
        val_set = set(images[:val_count])
        for img in images:
            split = "val" if img in val_set else "train"
            dst = out_dir / split / cls_dir.name / img.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst)
        print(f"{cls_dir.name}: total={len(images)} train={len(images)-val_count} val={val_count}")
    print(f"dataset: {out_dir}")


if __name__ == "__main__":
    main()
