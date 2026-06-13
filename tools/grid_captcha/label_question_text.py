#!/usr/bin/env python3
# coding: utf-8
"""Interactively label question_raw.png text into collector labels/*.json.

This helper writes human-provided text to `questionDescription`. It does not
infer labels automatically.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Label grid question text into labels JSON")
    parser.add_argument("--collector-output", default="/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output")
    parser.add_argument("--label-field", default="questionDescription")
    parser.add_argument("--open-image", action="store_true", help="open each question image with macOS open before prompting")
    parser.add_argument("--overwrite", action="store_true", help="ask even if label already exists")
    args = parser.parse_args()

    output_root = Path(args.collector_output).resolve()
    labels_dir = output_root / "labels"
    paths = sorted(labels_dir.glob("grid_*.json"))
    if not paths:
        raise SystemExit(f"no labels found under {labels_dir}")

    updated = 0
    skipped = 0
    for label_path in paths:
        data = read_json(label_path)
        current = str(data.get(args.label_field) or "").strip()
        if current and not args.overwrite:
            skipped += 1
            continue
        image = resolve_question_image(output_root, data)
        if image is None:
            print(f"[skip] missing question image for {label_path}")
            skipped += 1
            continue
        print("\n" + "=" * 80)
        print(f"sampleId: {data.get('sampleId') or label_path.stem}")
        print(f"image: {image}")
        print(f"current: {current or '<empty>'}")
        if args.open_image:
            subprocess.run(["open", str(image)], check=False)
        text = input("question text (empty=skip, q=quit): ").strip()
        if text.lower() == "q":
            break
        if not text:
            skipped += 1
            continue
        data[args.label_field] = text
        write_json(label_path, data)
        updated += 1
        print(f"[ok] {label_path} -> {text}")

    print(f"done updated={updated} skipped={skipped}")


if __name__ == "__main__":
    main()
