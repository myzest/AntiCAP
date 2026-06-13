#!/usr/bin/env python3
# coding: utf-8
"""Parse Chinese 3x3 grid CAPTCHA question rules.

This parser is intentionally conservative: it extracts only the operator,
count, target phrase, and optional color/object hints from the question text.
It does not infer tile labels, bbox annotations, or answers.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Dict, Optional

COLOR_WORDS = (
    "红色",
    "绿色",
    "黄色",
    "紫色",
    "白色",
    "橙色",
    "蓝色",
    "黑色",
)

# Observed grid object vocabulary. It is used for field normalization only;
# unknown targets are still preserved as raw target text.
OBJECT_WORDS = (
    "卷心菜",
    "番茄",
    "辣椒",
    "萝卜",
    "黄瓜",
    "洋葱",
    "蘑菇",
    "大蒜",
    "生姜",
    "南瓜",
)

OPERATOR_ALIASES = {
    "正好": "exact",
    "只有": "only",
    "少于": "lt",
    "小于": "lt",
    "多于": "gt",
    "超过": "gt",
    "至少": "gte",
    "不少于": "gte",
    "等于": "exact",
}

OPERATOR_PATTERNS = (
    ("gte", re.compile(r"^(?:至少|不少于)(?P<count>\d+)个(?P<target>.+)$")),
    ("gt", re.compile(r"^(?:多于|超过)(?P<count>\d+)个(?P<target>.+)$")),
    ("lt", re.compile(r"^(?:少于|小于)(?P<count>\d+)个(?P<target>.+)$")),
    ("only", re.compile(r"^只有(?P<count>\d+)个(?P<target>.+)$")),
    ("exact", re.compile(r"^(?:正好|等于)(?P<count>\d+)个(?P<target>.+)$")),
)


def normalize_text(text: str) -> str:
    """Normalize punctuation/spacing while preserving Chinese semantics."""
    return re.sub(r"\s+", "", str(text or "").strip())


def compact_target(text: str) -> str:
    """Convert phrases like '红色的番茄' to '红色番茄' for matching."""
    return str(text or "").replace("的", "")


def detect_color(target: str) -> Optional[str]:
    compact = compact_target(target)
    for color in COLOR_WORDS:
        if color in compact:
            return color
    return None


def detect_object(target: str) -> Optional[str]:
    compact = compact_target(target)
    # Longest-first avoids accidental shorter matches if vocabulary expands.
    for name in sorted(OBJECT_WORDS, key=len, reverse=True):
        if name in compact:
            return name
    return None


def normalize_suffix_color(color_part: str) -> str:
    color_part = normalize_text(color_part)
    if not color_part:
        return color_part
    return color_part if color_part.endswith("色") else color_part + "色"


def parse_question_rule(question: str) -> Dict[str, object]:
    """Parse a question such as '至少2个红色的辣椒'.

    Returns a JSON-serializable dict. ``ok=False`` means the parser could not
    confidently identify the operator/count structure; the raw text is still
    preserved for manual review.
    """
    raw = str(question or "")
    text = normalize_text(raw)
    result = {
        "raw": raw,
        "normalized": text,
        "ok": False,
        "operator": None,
        "operatorText": None,
        "count": None,
        "target": "",
        "targetNormalized": "",
        "object": None,
        "color": None,
        "hasColorConstraint": False,
        "notes": [],
    }
    if not text:
        result["notes"] = ["empty_question"]
        return result

    for operator, pattern in OPERATOR_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue

        count = int(match.group("count"))
        target = normalize_text(match.group("target"))

        # Observed alternate form: 正好1个卷心菜且是绿色.
        suffix_match = re.match(r"^(?P<object>.+?)且是(?P<color>.+)$", target)
        suffix_color = None
        if suffix_match:
            obj_part = normalize_text(suffix_match.group("object"))
            suffix_color = normalize_suffix_color(suffix_match.group("color"))
            target = "%s的%s" % (suffix_color, obj_part)

        color = suffix_color or detect_color(target)
        obj = detect_object(target)
        if obj and color:
            target_normalized = "%s的%s" % (color, obj)
        elif obj:
            target_normalized = obj
        else:
            target_normalized = target

        op_text = None
        for alias, value in OPERATOR_ALIASES.items():
            if value == operator and text.startswith(alias):
                op_text = alias
                break

        result.update(
            {
                "ok": True,
                "operator": operator,
                "operatorText": op_text,
                "count": count,
                "target": target,
                "targetNormalized": target_normalized,
                "object": obj,
                "color": color,
                "hasColorConstraint": bool(color),
            }
        )
        if operator == "only":
            result["notes"] = ["only_treated_as_exact_for_counting"]
        return result

    result["notes"] = ["unparsed_pattern"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse grid CAPTCHA Chinese question rules")
    parser.add_argument("questions", nargs="*", help="question text; if omitted, read lines from stdin")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    args = parser.parse_args()

    questions = args.questions
    if not questions:
        import sys

        questions = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    parsed = [parse_question_rule(q) for q in questions]
    if args.pretty or len(parsed) != 1:
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(parsed[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
