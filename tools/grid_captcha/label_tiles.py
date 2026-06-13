#!/usr/bin/env python3
# coding: utf-8
"""Interactive semi-automatic labeling for sliced grid tiles."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image

from common import iter_images


def collect_tiles(path: Path):
    if path.is_dir():
        return [p for p in sorted(path.rglob("tile_*.png"))]
    return list(iter_images(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Label tile images into dataset/class_name/")
    parser.add_argument("tiles", help="directory containing tile_*.png, or image directory")
    parser.add_argument("--dataset-dir", default="dataset_raw", help="output dataset root")
    parser.add_argument("--classes", default="", help="optional comma-separated allowed class names")
    parser.add_argument("--no-show", action="store_true", help="do not open image preview")
    parser.add_argument("--copy", action="store_true", help="copy instead of move; default copies to preserve source")
    args = parser.parse_args()

    tiles = collect_tiles(Path(args.tiles).resolve())
    if not tiles:
        raise SystemExit("no tile images found")
    dataset_dir = Path(args.dataset_dir).resolve()
    allowed = [x.strip() for x in args.classes.split(",") if x.strip()]
    print(f"共 {len(tiles)} 张 tile。输入类别名保存；空回车跳过；输入 q 退出。")
    if allowed:
        print("允许类别：" + ", ".join(allowed))

    for i, tile in enumerate(tiles, 1):
        print(f"\n[{i}/{len(tiles)}] {tile}")
        if not args.no_show:
            Image.open(tile).show(title=tile.name)
        while True:
            label = input("class> ").strip()
            if label.lower() in {"q", "quit", "exit"}:
                return
            if not label:
                print("skip")
                break
            if allowed and label not in allowed:
                print("类别不在 --classes 中，请重新输入。")
                continue
            dst_dir = dataset_dir / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            # Preserve sample context in filename to reduce collisions.
            sample = tile.parent.name
            dst = dst_dir / f"{sample}_{tile.name}"
            n = 1
            while dst.exists():
                dst = dst_dir / f"{sample}_{tile.stem}_{n}{tile.suffix}"
                n += 1
            shutil.copy2(tile, dst)
            print(f"saved: {dst}")
            break


if __name__ == "__main__":
    main()
