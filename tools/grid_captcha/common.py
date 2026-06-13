# coding: utf-8
"""Utilities for local 3x3 semantic grid CAPTCHA data preparation."""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

try:
    import cv2
except Exception:  # pragma: no cover - optional for manual bbox workflows
    cv2 = None
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BBox = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class TileBox:
    index: int
    bbox: BBox


@dataclass
class GridLayout:
    image_path: str
    image_size: Tuple[int, int]
    question_bbox: BBox
    grid_bbox: BBox
    rows: int
    cols: int
    gap: int
    tiles: List[TileBox]
    method: str = "manual-or-heuristic"

    def to_json_dict(self) -> dict:
        data = asdict(self)
        data["tiles"] = [{"index": t.index, "bbox": list(t.bbox)} for t in self.tiles]
        data["image_size"] = list(self.image_size)
        data["question_bbox"] = list(self.question_bbox)
        data["grid_bbox"] = list(self.grid_bbox)
        return data

    @classmethod
    def from_json_dict(cls, data: dict) -> "GridLayout":
        return cls(
            image_path=data.get("image_path", ""),
            image_size=tuple(data["image_size"]),
            question_bbox=tuple(data["question_bbox"]),
            grid_bbox=tuple(data["grid_bbox"]),
            rows=int(data.get("rows", 3)),
            cols=int(data.get("cols", 3)),
            gap=int(data.get("gap", 0)),
            tiles=[TileBox(int(t["index"]), tuple(t["bbox"])) for t in data["tiles"]],
            method=data.get("method", "json"),
        )


def parse_bbox(value: str) -> BBox:
    """Parse bbox as x,y,w,h or x1,y1,x2,y2 when prefixed with xyxy:."""
    value = value.strip()
    xyxy = value.startswith("xyxy:")
    if xyxy:
        value = value.split(":", 1)[1]
    parts = [int(float(x)) for x in re.split(r"[,\s]+", value) if x]
    if len(parts) != 4:
        raise ValueError(f"bbox must contain 4 numbers, got: {value!r}")
    if xyxy:
        x1, y1, x2, y2 = parts
        return x1, y1, x2 - x1, y2 - y1
    return tuple(parts)  # type: ignore[return-value]


def clamp_bbox(bbox: BBox, image_size: Tuple[int, int]) -> BBox:
    x, y, w, h = bbox
    iw, ih = image_size
    x = max(0, min(int(x), iw - 1))
    y = max(0, min(int(y), ih - 1))
    w = max(1, min(int(w), iw - x))
    h = max(1, min(int(h), ih - y))
    return x, y, w, h


def load_image(path_or_base64: str) -> Image.Image:
    try:
        p = Path(path_or_base64)
        if p.exists():
            return Image.open(p).convert("RGB")
    except OSError:
        pass
    raw = path_or_base64.strip()
    if raw.startswith("data:image"):
        raw = raw.split(",", 1)[1]
    data = base64.b64decode(raw)
    import io

    return Image.open(io.BytesIO(data)).convert("RGB")


def save_layout(layout: GridLayout, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(layout.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_layout(path: Path) -> GridLayout:
    return GridLayout.from_json_dict(json.loads(path.read_text(encoding="utf-8")))


def compute_tile_boxes(grid_bbox: BBox, rows: int = 3, cols: int = 3, gap: int = 0) -> List[TileBox]:
    x0, y0, gw, gh = grid_bbox
    if rows <= 0 or cols <= 0:
        raise ValueError("rows/cols must be positive")
    tile_w = (gw - gap * (cols - 1)) / cols
    tile_h = (gh - gap * (rows - 1)) / rows
    boxes: List[TileBox] = []
    idx = 1
    for r in range(rows):
        for c in range(cols):
            x = int(round(x0 + c * (tile_w + gap)))
            y = int(round(y0 + r * (tile_h + gap)))
            # Use adjacent rounded starts to avoid cumulative pixel loss.
            nx = int(round(x0 + (c + 1) * tile_w + c * gap)) if c == cols - 1 else int(round(x0 + (c + 1) * (tile_w + gap) - gap))
            ny = int(round(y0 + (r + 1) * tile_h + r * gap)) if r == rows - 1 else int(round(y0 + (r + 1) * (tile_h + gap) - gap))
            boxes.append(TileBox(idx, (x, y, max(1, nx - x), max(1, ny - y))))
            idx += 1
    return boxes


def _bbox_from_points(points: np.ndarray) -> Optional[BBox]:
    if points.size == 0:
        return None
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    return int(x), int(y), int(w), int(h)


def suggest_grid_bbox(image: Image.Image) -> Tuple[BBox, str]:
    """Best-effort 3x3 grid bbox detection.

    The script intentionally keeps this heuristic conservative. If it is wrong,
    pass --grid-bbox and reuse the same downstream scripts.
    """
    if cv2 is None:
        w, h = image.size
        side = min(w, int(h * 0.72))
        return clamp_bbox(((w - side) // 2, h - side, side, side), (w, h)), "fallback-bottom-square-no-cv2"

    arr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)

    # Focus on lower part: semantic grid CAPTCHAs usually have title/instruction at top.
    start_y = int(h * 0.18)
    roi = gray[start_y:, :]

    # Edge/content mask: combine Canny edges and non-background pixels.
    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    edges = cv2.Canny(blur, 60, 160)
    # Background is often near white. Keep enough dark/color structure.
    non_white = cv2.threshold(roi, 245, 255, cv2.THRESH_BINARY_INV)[1]
    mask = cv2.bitwise_or(edges, non_white)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Tuple[float, BBox]] = []
    image_area = w * h
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        y += start_y
        area = bw * bh
        if area < image_area * 0.08:
            continue
        ratio = bw / max(1, bh)
        # Grid may be square-ish; allow moderate top/bottom padding.
        if 0.65 <= ratio <= 1.45:
            lower_bonus = y / max(1, h)
            size_score = area / image_area
            square_score = 1.0 - min(1.0, abs(math.log(ratio)))
            candidates.append((size_score * 2 + square_score + lower_bonus, (x, y, bw, bh)))

    if candidates:
        _, bbox = max(candidates, key=lambda item: item[0])
        x, y, bw, bh = bbox
        pad = max(0, min(w, h) // 200)
        bbox = clamp_bbox((x - pad, y - pad, bw + 2 * pad, bh + 2 * pad), (w, h))
        return bbox, "heuristic-content-contour"

    # Fallback: largest centered square at bottom.
    side = min(w, int(h * 0.72))
    x = (w - side) // 2
    y = h - side
    return clamp_bbox((x, y, side, side), (w, h)), "fallback-bottom-square"


def build_layout(
    image: Image.Image,
    image_path: str = "",
    grid_bbox: Optional[BBox] = None,
    question_bbox: Optional[BBox] = None,
    rows: int = 3,
    cols: int = 3,
    gap: int = 0,
) -> GridLayout:
    iw, ih = image.size
    method = "manual"
    if grid_bbox is None:
        grid_bbox, method = suggest_grid_bbox(image)
    grid_bbox = clamp_bbox(grid_bbox, (iw, ih))
    gx, gy, gw, gh = grid_bbox
    if question_bbox is None:
        question_bbox = (0, 0, iw, max(1, gy))
    question_bbox = clamp_bbox(question_bbox, (iw, ih))
    tiles = [TileBox(t.index, clamp_bbox(t.bbox, (iw, ih))) for t in compute_tile_boxes(grid_bbox, rows, cols, gap)]
    return GridLayout(
        image_path=str(image_path),
        image_size=(iw, ih),
        question_bbox=question_bbox,
        grid_bbox=grid_bbox,
        rows=rows,
        cols=cols,
        gap=gap,
        tiles=tiles,
        method=method,
    )


def crop_bbox(image: Image.Image, bbox: BBox) -> Image.Image:
    x, y, w, h = bbox
    return image.crop((x, y, x + w, y + h))


def draw_layout(image: Image.Image, layout: GridLayout) -> Image.Image:
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    qx, qy, qw, qh = layout.question_bbox
    gx, gy, gw, gh = layout.grid_bbox
    draw.rectangle((qx, qy, qx + qw, qy + qh), outline=(0, 160, 255), width=2)
    draw.rectangle((gx, gy, gx + gw, gy + gh), outline=(255, 0, 0), width=3)
    for tile in layout.tiles:
        x, y, w, h = tile.bbox
        draw.rectangle((x, y, x + w, y + h), outline=(0, 220, 0), width=2)
        draw.text((x + 5, y + 5), str(tile.index), fill=(255, 0, 0))
    return out


def iter_images(path: Path) -> Iterable[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() in exts:
            yield p
