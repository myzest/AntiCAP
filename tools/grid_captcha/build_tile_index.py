#!/usr/bin/env python3
# coding: utf-8
"""Build a deduplicated tile index for 3x3 grid CAPTCHA samples.

The output is an auditable JSON index only. It does not create labels, bbox
annotations, pseudo labels, or training data. Repeated imageId values are
grouped so later manual labels can be propagated safely by exact imageId.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Counter as CounterType
from typing import Dict, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from parse_question_rule import parse_question_rule  # noqa: E402

PROJECT_ROOT = Path("/Users/zest/myworks/AntiCAP")
DEFAULT_OUTPUTS = [
    PROJECT_ROOT / "collectors/grid-captcha/output",
    PROJECT_ROOT / "collectors/grid-captcha/output_70",
]
DEFAULT_OUT = PROJECT_ROOT / "work/grid_tile_recognition/tile_index.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rel_to_abs(output_root: Path, rel_path: str) -> str:
    if not rel_path:
        return ""
    path = Path(rel_path)
    if path.is_absolute():
        return str(path)
    return str((output_root / path).resolve())


def iter_label_paths(output_roots: Iterable[Path]) -> Iterable[Tuple[Path, Path]]:
    for root in output_roots:
        labels_dir = root / "labels"
        if not labels_dir.exists():
            continue
        for label_path in sorted(labels_dir.glob("*.json")):
            yield root, label_path


def short_counter(counter: CounterType, limit: Optional[int] = None) -> List[dict]:
    items = counter.most_common(limit)
    return [{"value": str(value), "count": count} for value, count in items]


def build_index(output_roots: List[Path]) -> dict:
    samples: Dict[str, dict] = {}
    image_id_occurrences = defaultdict(list)
    warnings: List[dict] = []

    total_tiles = 0
    duplicate_sample_ids = Counter()

    for output_root, label_path in iter_label_paths(output_roots):
        label = read_json(label_path)
        sample_id = str(label.get("sampleId") or label_path.stem)
        if sample_id in samples:
            duplicate_sample_ids[sample_id] += 1
            sample_key = "%s#%d" % (sample_id, duplicate_sample_ids[sample_id] + 1)
            warnings.append(
                {
                    "type": "duplicate_sample_id",
                    "sampleId": sample_id,
                    "usedKey": sample_key,
                    "labelJson": str(label_path.resolve()),
                }
            )
        else:
            sample_key = sample_id

        question = str(label.get("questionDescription") or "")
        parsed = parse_question_rule(question)
        collector_output = str(output_root.resolve())
        assembled = rel_to_abs(output_root, str(label.get("assembledImage") or ""))
        question_raw = rel_to_abs(output_root, str(label.get("questionRawImage") or ""))
        question_image = rel_to_abs(output_root, str(label.get("questionImage") or ""))
        grid_images = label.get("gridImages") or []
        if len(grid_images) != 9:
            warnings.append(
                {
                    "type": "unexpected_grid_count",
                    "sampleId": sample_key,
                    "count": len(grid_images),
                    "labelJson": str(label_path.resolve()),
                }
            )

        sample_tiles = []
        for position, item in enumerate(grid_images):
            image_id = str(item.get("imageId") or "").strip()
            tile_index = int(item.get("index", position))
            tile_number = tile_index + 1
            tile_path = rel_to_abs(output_root, str(item.get("path") or ""))
            if not image_id:
                image_id = "__missing__:%s:%d" % (sample_key, tile_index)
                warnings.append({"type": "missing_image_id", "sampleId": sample_key, "tileIndex": tile_index})

            occurrence = {
                "sampleId": sample_key,
                "tileNumber": tile_number,
                "tileIndex": tile_index,
                "path": tile_path,
                "questionDescription": question,
                "parsedQuestion": parsed,
                "collectorOutput": collector_output,
                "assembledImage": assembled,
                "questionRawImage": question_raw,
            }
            image_id_occurrences[image_id].append(occurrence)
            sample_tiles.append(
                {
                    "tileNumber": tile_number,
                    "tileIndex": tile_index,
                    "imageId": image_id,
                    "path": tile_path,
                }
            )
            total_tiles += 1

        samples[sample_key] = {
            "sampleId": sample_key,
            "sourceSampleId": sample_id,
            "questionDescription": question,
            "parsedQuestion": parsed,
            "collectorOutput": collector_output,
            "labelJson": str(label_path.resolve()),
            "questionImage": question_image,
            "questionRawImage": question_raw,
            "assembledImage": assembled,
            "tiles": sorted(sample_tiles, key=lambda x: x["tileIndex"]),
            "createdAt": label.get("createdAt"),
            "sourceType": label.get("sourceType"),
        }

    image_ids = {}
    for image_id, occurrences in sorted(image_id_occurrences.items()):
        first = occurrences[0]
        question_targets = Counter(str(o.get("parsedQuestion", {}).get("targetNormalized") or "") for o in occurrences)
        image_ids[image_id] = {
            "imageId": image_id,
            "representativePath": first.get("path", ""),
            "occurrenceCount": len(occurrences),
            "occurrences": sorted(occurrences, key=lambda o: (o["sampleId"], o["tileIndex"])),
            "questionTargetHints": short_counter(question_targets),
        }

    target_counter = Counter(str(s["parsedQuestion"].get("targetNormalized") or s["questionDescription"]) for s in samples.values())
    operator_counter = Counter(str(s["parsedQuestion"].get("operator") or "unparsed") for s in samples.values())
    object_counter = Counter(str(s["parsedQuestion"].get("object") or "unknown") for s in samples.values())
    color_counter = Counter(str(s["parsedQuestion"].get("color") or "无颜色约束") for s in samples.values())
    reuse_counter = Counter(item["occurrenceCount"] for item in image_ids.values())
    multi_reuse = sum(1 for item in image_ids.values() if item["occurrenceCount"] > 1)
    unparsed = [s["sampleId"] for s in samples.values() if not s["parsedQuestion"].get("ok")]

    stats = {
        "totalSamples": len(samples),
        "totalTiles": total_tiles,
        "uniqueImageIds": len(image_ids),
        "samplesWithUnparsedQuestion": len(unparsed),
        "unparsedSampleIds": unparsed,
        "questionTargetDistribution": short_counter(target_counter),
        "operatorDistribution": short_counter(operator_counter),
        "objectDistribution": short_counter(object_counter),
        "colorDistribution": short_counter(color_counter),
        "imageIdReuseDistribution": [
            {"occurrenceCount": occurrence_count, "uniqueImageIds": count}
            for occurrence_count, count in sorted(reuse_counter.items())
        ],
        "imageIdsAppearingOnce": reuse_counter.get(1, 0),
        "imageIdsAppearingMultipleTimes": multi_reuse,
        "estimatedManualUniqueImageIds": len(image_ids),
        "estimatedManualSamples": len(samples),
        "warningsCount": len(warnings),
    }

    return {
        "kind": "grid_tile_recognition_index",
        "version": 1,
        "description": "Deduplicated tile index built from collector labels; no inferred labels or bbox annotations.",
        "collectorOutputs": [str(p.resolve()) for p in output_roots],
        "stats": stats,
        "samples": dict(sorted(samples.items())),
        "imageIds": image_ids,
        "warnings": warnings,
    }


def print_stats(index: dict) -> None:
    stats = index["stats"]
    print("Grid tile index statistics")
    print("=" * 32)
    print("total samples: %s" % stats["totalSamples"])
    print("total tiles: %s" % stats["totalTiles"])
    print("unique imageId: %s" % stats["uniqueImageIds"])
    print("imageId only once: %s" % stats["imageIdsAppearingOnce"])
    print("imageId multiple times: %s" % stats["imageIdsAppearingMultipleTimes"])
    print("estimated manual unique imageIds: %s" % stats["estimatedManualUniqueImageIds"])
    print("unparsed questions: %s" % stats["samplesWithUnparsedQuestion"])
    if stats.get("warningsCount"):
        print("warnings: %s" % stats["warningsCount"])

    print("\nquestion target distribution:")
    for row in stats["questionTargetDistribution"]:
        print("  %3d  %s" % (row["count"], row["value"]))

    print("\nimageId reuse distribution:")
    for row in stats["imageIdReuseDistribution"]:
        print("  occurrence=%-2s uniqueImageIds=%s" % (row["occurrenceCount"], row["uniqueImageIds"]))

    print("\noperator distribution:")
    for row in stats["operatorDistribution"]:
        print("  %3d  %s" % (row["count"], row["value"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated 3x3 grid tile index")
    parser.add_argument("--collector-output", action="append", dest="collector_outputs", help="collector output root; repeatable")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    output_roots = [Path(p).resolve() for p in (args.collector_outputs or DEFAULT_OUTPUTS)]
    missing = [str(p) for p in output_roots if not (p / "labels").exists()]
    if missing:
        raise SystemExit("missing labels directory: " + ", ".join(missing))

    index = build_index(output_roots)
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print_stats(index)
    print("\nout: %s" % out)


if __name__ == "__main__":
    main()
