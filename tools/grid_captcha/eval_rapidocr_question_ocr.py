#!/usr/bin/env python3
# coding: utf-8
"""Evaluate official RapidOCR on grid CAPTCHA question_raw.png samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class Sample:
    sample_id: str
    image: Path
    text: str
    collector_output: Path


def normalize_text(text: str) -> str:
    text = str(text or "")
    text = text.replace(" ", "").replace("\t", "").replace("\n", "")
    text = text.replace("，", "").replace(",", "").replace("。", "")
    text = text.replace("？", "").replace("?", "")
    return text.strip()


def clean_semantic_text(text: str) -> str:
    return "".join(ch for ch in str(text or "") if "\u4e00" <= ch <= "\u9fff" or ch.isdigit())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, target: str) -> float:
    pred_n = normalize_text(pred)
    target_n = normalize_text(target)
    if not target_n:
        return 1.0 if not pred_n else 0.0
    return max(0.0, 1.0 - levenshtein(pred_n, target_n) / len(target_n))


def load_samples(collector_outputs: Iterable[Path]) -> List[Sample]:
    samples: List[Sample] = []
    for out_dir in collector_outputs:
        labels_dir = out_dir / "labels"
        images_dir = out_dir / "images"
        if not labels_dir.exists():
            raise FileNotFoundError(f"labels dir not found: {labels_dir}")
        for label_path in sorted(labels_dir.glob("*.json")):
            data = json.loads(label_path.read_text(encoding="utf-8"))
            text = str(data.get("questionDescription") or "").strip()
            if not text:
                continue
            language = str(data.get("language") or "").strip().lower()
            if language and language != "cn":
                continue
            sample_id = label_path.stem
            image = images_dir / sample_id / "question_raw.png"
            if not image.exists():
                raise FileNotFoundError(f"question_raw.png not found: {image}")
            samples.append(Sample(sample_id=sample_id, image=image, text=text, collector_output=out_dir))
    return samples


def extract_text(result) -> tuple[str, Optional[float], dict]:
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if txts:
        text = "".join(str(x) for x in txts)
        score = float(scores[0]) if scores else None
        return text, score, {"txts": list(txts), "scores": list(scores) if scores else None}

    # RapidOCROutput with detection may expose word_results when detection is empty.
    word_results = getattr(result, "word_results", None)
    if word_results:
        texts = []
        scores_list = []
        for item in word_results:
            if not item:
                continue
            try:
                text_item, score_item = item[0], item[1]
            except Exception:
                continue
            if text_item:
                texts.append(str(text_item))
                if isinstance(score_item, (int, float)):
                    scores_list.append(float(score_item))
        if texts:
            return "".join(texts), (sum(scores_list) / len(scores_list) if scores_list else None), {"word_results": repr(word_results)}
    return "", None, {"repr": repr(result)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RapidOCR on grid CAPTCHA question OCR samples")
    parser.add_argument("--collector-output", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/Users/zest/myworks/AntiCAP/work/grid_question_ocr/rapidocr_eval_100.json"))
    parser.add_argument("--mode", choices=["rec", "det"], default="rec", help="rec disables text detection for cropped single-line question images")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from rapidocr import RapidOCR

    samples = load_samples(args.collector_output)
    if args.limit > 0:
        samples = samples[: args.limit]
    print(f"samples={len(samples)} mode={args.mode}")

    engine = RapidOCR()
    rows = []
    exact = 0
    clean_exact = 0
    total_char_acc = 0.0
    total_time = 0.0

    for idx, sample in enumerate(samples, 1):
        started = time.perf_counter()
        if args.mode == "rec":
            result = engine(str(sample.image), use_det=False, use_cls=False, use_rec=True)
        else:
            result = engine(str(sample.image))
        elapsed = time.perf_counter() - started
        total_time += elapsed
        pred, score, raw = extract_text(result)
        pred_n = normalize_text(pred)
        target_n = normalize_text(sample.text)
        ok = pred_n == target_n
        clean_prediction = clean_semantic_text(pred)
        clean_target = clean_semantic_text(sample.text)
        clean_ok = clean_prediction == clean_target
        exact += int(ok)
        clean_exact += int(clean_ok)
        acc = char_accuracy(pred, sample.text)
        total_char_acc += acc
        row = {
            "sampleId": sample.sample_id,
            "image": str(sample.image),
            "target": sample.text,
            "prediction": pred,
            "normalizedTarget": target_n,
            "normalizedPrediction": pred_n,
            "exact": ok,
            "cleanPrediction": clean_prediction,
            "cleanTarget": clean_target,
            "cleanExact": clean_ok,
            "charAccuracy": round(acc, 6),
            "score": score,
            "elapsedMs": round(elapsed * 1000, 3),
            "collectorOutput": str(sample.collector_output),
            "raw": raw,
        }
        rows.append(row)
        print(f"[{idx:03d}/{len(samples):03d}] {'OK ' if ok else 'ERR'} target={sample.text} pred={pred} score={score} time_ms={elapsed*1000:.1f}")

    summary = {
        "mode": args.mode,
        "total": len(samples),
        "exact": exact,
        "exactRate": round(exact / max(1, len(samples)), 6),
        "cleanExact": clean_exact,
        "cleanExactRate": round(clean_exact / max(1, len(samples)), 6),
        "charAccuracyAvg": round(total_char_acc / max(1, len(samples)), 6),
        "elapsedTotalSec": round(total_time, 6),
        "elapsedAvgMs": round(total_time * 1000 / max(1, len(samples)), 3),
        "errors": [r for r in rows if not r["exact"]],
    }
    output = {"summary": summary, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
