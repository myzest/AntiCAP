#!/usr/bin/env python3
# coding: utf-8
"""Export question_raw.png images and human labels for OCR training.

Labels are read from collector label JSON field `questionDescription` by default.
This script never invents or OCRs labels. Empty labels are skipped unless
--allow-empty is specified for manifest-only auditing.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def resolve_question_image(output_root: Path, label: dict) -> Optional[Path]:
    rel = label.get("questionRawImage") or ""
    if rel and (output_root / rel).exists():
        return output_root / rel
    sample_id = label.get("sampleId")
    if sample_id:
        fallback = output_root / "images" / sample_id / "question_raw.png"
        if fallback.exists():
            return fallback
    rel = label.get("questionImage") or ""
    if rel and (output_root / rel).exists():
        return output_root / rel
    return None


def split_rows(rows: List[dict], val_ratio: float, seed: int) -> Dict[str, List[dict]]:
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    if len(rows) <= 1 or val_ratio <= 0:
        return {"train": rows, "val": []}
    val_count = max(1, round(len(rows) * val_ratio))
    return {"train": rows[val_count:], "val": rows[:val_count]}


def collect_rows(output_roots: Sequence[Path], label_field: str, allow_empty: bool):
    rows = []
    skipped_empty = 0
    skipped_missing_image = 0
    for output_root in output_roots:
        labels_dir = output_root / "labels"
        if not labels_dir.exists():
            raise SystemExit(f"labels dir not found: {labels_dir}")
        for label_path in sorted(labels_dir.glob("grid_*.json")):
            label = read_json(label_path)
            sample_id = label.get("sampleId") or label_path.stem
            text = str(label.get(label_field) or "").strip()
            image = resolve_question_image(output_root, label)
            if image is None:
                skipped_missing_image += 1
                continue
            if not text and not allow_empty:
                skipped_empty += 1
                continue
            source_name = output_root.name.replace("/", "_")
            rows.append({
                "sampleId": sample_id,
                "datasetSampleId": f"{source_name}_{sample_id}",
                "text": text,
                "sourceImage": str(image),
                "sourceLabelJson": str(label_path),
                "sourceOutput": str(output_root),
            })
    return rows, skipped_empty, skipped_missing_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Export grid question OCR dataset from collector output")
    parser.add_argument("--collector-output", action="append", default=None, help="Collector output root. Repeat to merge multiple outputs.")
    parser.add_argument("--out-dir", default="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/dataset")
    parser.add_argument("--label-field", default="questionDescription", help="label JSON field containing human question text")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--allow-empty", action="store_true", help="include empty labels in manifest only; training still requires labels")
    args = parser.parse_args()

    collector_outputs = args.collector_output or ["/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output"]
    output_roots = [Path(x).resolve() for x in collector_outputs]
    out_dir = Path(args.out_dir).resolve()

    rows, skipped_empty, skipped_missing_image = collect_rows(output_roots, args.label_field, args.allow_empty)

    if not rows:
        raise SystemExit(
            f"no labeled question rows found. Fill `{args.label_field}` in collector labels/grid_*.json first "
            f"or run with --allow-empty for audit export. skipped_empty={skipped_empty} skipped_missing_image={skipped_missing_image}"
        )

    splits = split_rows(rows, args.val_ratio, args.seed)
    manifest = {
        "sources": [str(p) for p in output_roots],
        "labelField": args.label_field,
        "items": [],
        "skippedEmpty": skipped_empty,
        "skippedMissingImage": skipped_missing_image,
    }
    charset_chars = set()

    for split, items in splits.items():
        image_dir = out_dir / "images" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for item in items:
            src = Path(item["sourceImage"])
            dst = image_dir / f"{item.get('datasetSampleId') or item['sampleId']}{src.suffix.lower() or '.png'}"
            shutil.copy2(src, dst)
            rel = dst.relative_to(out_dir).as_posix()
            lines.append(json.dumps({"image": rel, "text": item["text"]}, ensure_ascii=False))
            charset_chars.update(item["text"])
            manifest["items"].append({
                "split": split,
                "sampleId": item["sampleId"],
                "datasetSampleId": item.get("datasetSampleId") or item["sampleId"],
                "image": str(dst),
                "text": item["text"],
                "sourceImage": item["sourceImage"],
                "sourceLabelJson": item["sourceLabelJson"],
                "sourceOutput": item.get("sourceOutput", ""),
            })
        (out_dir / f"{split}.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    charset = ["<blank>"] + sorted(charset_chars)
    write_json(out_dir / "charset.json", {"blank": 0, "chars": charset})
    write_json(out_dir / "manifest.json", manifest)
    print(f"records: {len(rows)}")
    print(f"train: {len(splits['train'])}")
    print(f"val: {len(splits['val'])}")
    print(f"skipped_empty: {skipped_empty}")
    print(f"skipped_missing_image: {skipped_missing_image}")
    print(f"out_dir: {out_dir}")


if __name__ == "__main__":
    main()
