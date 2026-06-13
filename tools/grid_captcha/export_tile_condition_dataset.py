#!/usr/bin/env python3
# coding: utf-8
"""Export a condition-aware binary dataset for grid tile recognition.

The input is a candidate prediction JSON, typically GPT visual candidates with
``confirmed=false`` and ``source=gpt55_visual_candidate``. Each exported label
means: this tile is predicted to satisfy the full question rule for its sample
(target object, optional color, operator, and count). The script copies images
under work/ only; it does not create bbox data, YOLO annotations, or human labels.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

PROJECT = Path("/Users/zest/myworks/AntiCAP")
DEFAULT_INDEX = PROJECT / "work/grid_tile_recognition/tile_index.json"
DEFAULT_PREDS = PROJECT / "work/grid_tile_recognition/tile_gpt55_predictions.json"
DEFAULT_OUT = PROJECT / "work/grid_tile_recognition/condition_dataset_v1"

OBJECTS = ["卷心菜", "番茄", "辣椒", "萝卜", "黄瓜", "洋葱", "蘑菇", "大蒜", "生姜", "南瓜"]
COLORS = ["红色", "绿色", "黄色", "紫色", "白色", "橙色", "蓝色", "黑色"]
OPS = ["exact", "only", "lt", "gt", "gte"]


def encode_rule(parsed: Dict[str, object]) -> List[float]:
    vec = []
    obj = parsed.get("object")
    color = parsed.get("color")
    op = parsed.get("operator")
    count = int(parsed.get("count") or 0)
    vec += [1.0 if obj == x else 0.0 for x in OBJECTS]
    vec += [1.0 if color == x else 0.0 for x in COLORS]
    vec += [1.0 if op == x else 0.0 for x in OPS]
    vec += [count / 9.0]
    vec += [1.0 if color else 0.0]
    return vec


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export condition-aware binary tile dataset from candidate predictions")
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--predictions", default=str(DEFAULT_PREDS))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    index_path = Path(args.index).resolve()
    predictions_path = Path(args.predictions).resolve()
    out = Path(args.out_dir).resolve()

    index = read_json(index_path)
    predictions = read_json(predictions_path)

    if out.exists():
        shutil.rmtree(out)
    for split in ["train", "val"]:
        for cls in ["negative", "positive"]:
            (out / split / cls).mkdir(parents=True, exist_ok=True)

    rows = []
    samples = index.get("samples", {})
    for sample_id, prediction in predictions.get("samples", {}).items():
        sample = samples.get(sample_id)
        if not sample:
            continue
        positive_tiles = set(int(x) for x in prediction.get("positiveTiles", []) if 1 <= int(x) <= 9)
        parsed = sample.get("parsedQuestion", {})
        for tile in sample.get("tiles", []):
            tile_number = int(tile["tileNumber"])
            label = 1 if tile_number in positive_tiles else 0
            rows.append(
                {
                    "sampleId": sample_id,
                    "tileNumber": tile_number,
                    "tilePath": tile["path"],
                    "imageId": tile["imageId"],
                    "label": label,
                    "parsedQuestion": parsed,
                    "questionDescription": sample.get("questionDescription", ""),
                    "needsReview": bool(prediction.get("needsReview")),
                    "candidateSource": prediction.get("source") or predictions.get("source") or "unknown",
                    "candidateConfirmed": bool(prediction.get("confirmed", predictions.get("confirmed", False))),
                }
            )

    # Group split by sampleId to avoid leakage between tiles from the same challenge.
    sample_ids = sorted(set(r["sampleId"] for r in rows))
    random.shuffle(sample_ids)
    val_ids = set(sample_ids[: max(1, int(len(sample_ids) * 0.2))]) if sample_ids else set()

    manifest = []
    for row in rows:
        split = "val" if row["sampleId"] in val_ids else "train"
        class_name = "positive" if row["label"] else "negative"
        src = Path(row["tilePath"])
        filename = "%s_tile%s_%s" % (row["sampleId"], row["tileNumber"], src.name)
        dst = out / split / class_name / filename
        shutil.copy2(src, dst)
        item = dict(row)
        item["split"] = split
        item["className"] = class_name
        item["exportPath"] = str(dst)
        item["ruleVector"] = encode_rule(row["parsedQuestion"])
        manifest.append(item)

    meta = {
        "kind": "grid_tile_condition_dataset",
        "version": 1,
        "labelSemantics": "binary_tile_satisfies_full_question_rule",
        "description": "Condition-aware binary dataset from visual candidate predictions; labels are not human-confirmed unless source explicitly says so.",
        "objects": OBJECTS,
        "colors": COLORS,
        "operators": OPS,
        "ruleVectorSize": len(encode_rule({})),
        "sourceIndex": str(index_path),
        "sourcePredictions": str(predictions_path),
        "source": predictions.get("source", "unknown"),
        "confirmed": bool(predictions.get("confirmed", False)),
        "stats": {},
    }
    for split in ["train", "val"]:
        subset = [r for r in manifest if r["split"] == split]
        meta["stats"][split] = {
            "total": len(subset),
            "positive": sum(r["label"] for r in subset),
            "negative": sum(1 - r["label"] for r in subset),
            "samples": len(set(r["sampleId"] for r in subset)),
        }

    (out / "manifest.json").write_text(json.dumps({"meta": meta, "items": manifest}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out)
    print(json.dumps(meta["stats"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
