#!/usr/bin/env python3
# coding: utf-8
"""Export collected grid CAPTCHA samples into a YOLO labeling/training skeleton.

This script does not invent bounding boxes. It prepares images, empty label
files, data.yaml, and a manifest for manual/semi-automatic annotation.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def split_items(items: List[dict], val_ratio: float, seed: int) -> Dict[str, List[dict]]:
    items = list(items)
    random.Random(seed).shuffle(items)
    if len(items) <= 1:
        return {"train": items, "val": []}
    val_count = max(1, round(len(items) * val_ratio))
    return {"train": items[val_count:], "val": items[:val_count]}


def make_data_yaml(out_dir: Path, classes: List[str]) -> str:
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    return f"path: {out_dir}\ntrain: images/train\nval: images/val\nnc: {len(classes)}\nnames:\n{names}\n"


def resolve_rel(output_root: Path, rel: str) -> Optional[Path]:
    if not rel:
        return None
    path = output_root / rel
    return path if path.exists() else None


def fallback_question_raw(output_root: Path, sample_id: str) -> Optional[Path]:
    path = output_root / "images" / sample_id / "question_raw.png"
    return path if path.exists() else None


def load_collected(labels_dir: Path, output_root: Path, mode: str) -> List[dict]:
    records = []
    for label_path in sorted(labels_dir.glob("grid_*.json")):
        data = read_json(label_path)
        sample_id = data["sampleId"]
        question_raw = (
            resolve_rel(output_root, data.get("questionRawImage", ""))
            or fallback_question_raw(output_root, sample_id)
        )
        question_image = resolve_rel(output_root, data.get("questionImage", ""))
        assembled_image = resolve_rel(output_root, data.get("assembledImage", ""))
        if mode == "assembled":
            rel = data.get("assembledImage", "")
            if not rel:
                continue
            src = output_root / rel
            records.append({
                "sampleId": sample_id,
                "kind": "assembled",
                "index": None,
                "imageId": "",
                "src": src,
                "fileStem": sample_id,
                "labelJson": label_path,
                "questionRawImage": question_raw,
                "questionImage": question_image,
                "assembledImage": assembled_image,
            })
        elif mode == "tiles":
            for grid in data.get("gridImages", []):
                rel = grid.get("path", "")
                if not rel:
                    continue
                src = output_root / rel
                idx = int(grid.get("index", -1))
                image_id = str(grid.get("imageId", ""))
                records.append({
                    "sampleId": sample_id,
                    "kind": "tile",
                    "index": idx,
                    "imageId": image_id,
                    "src": src,
                    "fileStem": f"{sample_id}_tile_{idx:02d}",
                    "labelJson": label_path,
                    "questionRawImage": question_raw,
                    "questionImage": question_image,
                    "assembledImage": assembled_image,
                })
        else:
            raise ValueError(f"unsupported mode: {mode}")
    return [r for r in records if r["src"].exists()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export grid CAPTCHA collected samples to YOLO dataset skeleton")
    parser.add_argument("--collector-output", default="/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output", help="collector output root")
    parser.add_argument("--out-dir", default="/Users/zest/myworks/AntiCAP/work/grid_yolo", help="YOLO dataset output dir")
    parser.add_argument("--mode", choices=["assembled", "tiles"], default="tiles", help="export assembled whole-grid images or per-tile images")
    parser.add_argument("--classes", required=True, help="comma-separated class names, e.g. apple,banana,car,shirt")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--empty-labels", action="store_true", help="create empty .txt labels so images can be opened by YOLO tools immediately")
    args = parser.parse_args()

    output_root = Path(args.collector_output).resolve()
    labels_dir = output_root / "labels"
    out_dir = Path(args.out_dir).resolve()
    classes = [x.strip() for x in args.classes.split(",") if x.strip()]
    if not classes:
        raise SystemExit("--classes must contain at least one class")
    records = load_collected(labels_dir, output_root, args.mode)
    if not records:
        raise SystemExit(f"no collected records found under {labels_dir}")

    splits = split_items(records, args.val_ratio, args.seed)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = {
        "source": str(output_root),
        "mode": args.mode,
        "classes": classes,
        "class_to_id": {name: i for i, name in enumerate(classes)},
        "note": "YOLO label files are intentionally empty/missing until manual annotation; this exporter never invents bounding boxes.",
        "items": [],
    }

    for split, items in splits.items():
        for item in items:
            suffix = item["src"].suffix.lower() or ".png"
            # YOLO commonly accepts png/jpg. Keep original webp for raw fidelity;
            # annotation tools like CVAT/Label Studio usually support it. Convert later if needed.
            image_dst = out_dir / "images" / split / f"{item['fileStem']}{suffix}"
            label_dst = out_dir / "labels" / split / f"{item['fileStem']}.txt"
            copy_image(item["src"], image_dst)
            if args.empty_labels:
                write_text(label_dst, "")
            else:
                label_dst.parent.mkdir(parents=True, exist_ok=True)
            manifest["items"].append({
                "split": split,
                "sampleId": item["sampleId"],
                "kind": item["kind"],
                "index": item["index"],
                "imageId": item["imageId"],
                "image": str(image_dst),
                "label": str(label_dst),
                "sourceImage": str(item["src"]),
                "sourceLabelJson": str(item["labelJson"]),
                "sourceQuestionRawImage": str(item["questionRawImage"]) if item["questionRawImage"] else "",
                "sourceQuestionImage": str(item["questionImage"]) if item["questionImage"] else "",
                "sourceAssembledImage": str(item["assembledImage"]) if item["assembledImage"] else "",
                "tileNumber": (item["index"] + 1) if item["index"] is not None else None,
                "annotated": False,
            })

    write_text(out_dir / "data.yaml", make_data_yaml(out_dir, classes))
    write_text(out_dir / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    write_text(out_dir / "README.md", f"""# YOLO dataset skeleton

Source: `{output_root}`
Mode: `{args.mode}`

## Classes

{chr(10).join(f'- {i}: {c}' for i, c in enumerate(classes))}

## Directory

```text
{out_dir}/
├── data.yaml
├── manifest.json
├── images/train
├── images/val
├── labels/train
└── labels/val
```

## Annotation format

Each YOLO label line:

```text
class_id x_center y_center width height
```

Coordinates are normalized to image width/height.

This exporter does not create fake boxes. Fill `labels/**/*.txt` using CVAT, Label Studio, labelImg, Roboflow, or another annotation tool.
""")

    print(f"records: {len(records)}")
    print(f"train: {len(splits['train'])}")
    print(f"val: {len(splits['val'])}")
    print(f"out_dir: {out_dir}")
    print(f"data_yaml: {out_dir / 'data.yaml'}")
    print(f"manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
