# coding=utf-8
"""Generic 3x3 grid CAPTCHA selection helper.

The detector is intentionally generic: YOLO detects objects inside each tile,
and the rule layer maps detected class names to requested targets. It does not
bind to a site name or to one fixed class vocabulary.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from ..utils.common import decode_base64_to_image

BBox = Tuple[int, int, int, int]  # x, y, w, h


def _pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def _gray(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(_pil_to_rgb_array(image), cv2.COLOR_RGB2GRAY)


def _parse_bbox(value: Optional[Union[str, Sequence[int], Sequence[float]]]) -> Optional[BBox]:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [x.strip() for x in value.split(",") if x.strip()]
        if len(parts) != 4:
            raise ValueError("grid_bbox string must be 'x,y,w,h'")
        nums = [float(x) for x in parts]
    else:
        if len(value) != 4:  # type: ignore[arg-type]
            raise ValueError("grid_bbox must contain 4 numbers: x,y,w,h")
        nums = [float(x) for x in value]  # type: ignore[union-attr]
    x, y, w, h = [int(round(v)) for v in nums]
    if w <= 0 or h <= 0:
        raise ValueError("grid_bbox width/height must be positive")
    return x, y, w, h


def _clamp_bbox(bbox: BBox, image_size: Tuple[int, int]) -> BBox:
    img_w, img_h = image_size
    x, y, w, h = bbox
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    return x, y, w, h


def _find_question_bbox(
    assembled: Image.Image,
    question: Image.Image,
    threshold: float = 0.45,
    scales: Optional[Iterable[float]] = None,
) -> Tuple[Optional[BBox], Dict[str, Any]]:
    """Find cleaned question image in assembled image using multi-scale TM."""
    src = _gray(assembled)
    tmpl0 = _gray(question)
    src_h, src_w = src.shape[:2]
    t_h0, t_w0 = tmpl0.shape[:2]
    if t_w0 < 2 or t_h0 < 2 or t_w0 > src_w or t_h0 > src_h:
        return None, {
            "found": False,
            "score": 0.0,
            "reason": "invalid_template_size",
            "templateSize": [int(t_w0), int(t_h0)],
            "imageSize": [int(src_w), int(src_h)],
        }

    if scales is None:
        # Keep 1.0 first because current assembled images embed question_raw.png
        # without rescaling; nearby scales support future renderers.
        scales = (1.0, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15, 0.8, 1.2)

    best: Dict[str, Any] = {"score": -1.0, "scale": 1.0, "bbox": None}
    for scale in scales:
        t_w = int(round(t_w0 * float(scale)))
        t_h = int(round(t_h0 * float(scale)))
        if t_w < 2 or t_h < 2 or t_w > src_w or t_h > src_h:
            continue
        tmpl = tmpl0 if abs(float(scale) - 1.0) < 1e-6 else cv2.resize(tmpl0, (t_w, t_h), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if float(max_val) > float(best["score"]):
            best = {
                "score": float(max_val),
                "scale": float(scale),
                "bbox": (int(max_loc[0]), int(max_loc[1]), int(t_w), int(t_h)),
            }

    found = best["bbox"] is not None and best["score"] >= threshold
    detail = {
        "found": bool(found),
        "score": round(float(best["score"]), 6),
        "scale": best["scale"],
        "bbox": list(best["bbox"]) if best["bbox"] else None,
        "threshold": threshold,
    }
    return (best["bbox"] if found else None), detail


def _fallback_grid_bbox(image_size: Tuple[int, int]) -> BBox:
    """Use the largest centered square as a grid-only fallback."""
    img_w, img_h = image_size
    side = min(img_w, img_h)
    x = int(round((img_w - side) / 2))
    y = int(round((img_h - side) / 2))
    return x, y, side, side


def _infer_grid_bbox(
    image_size: Tuple[int, int],
    question_bbox: Optional[BBox],
    source_mode: str,
    grid_bbox: Optional[BBox],
    cell_size: Optional[int],
    gap: int,
    question_grid_gap: int,
) -> Tuple[BBox, str]:
    img_w, img_h = image_size
    if grid_bbox is not None:
        return _clamp_bbox(grid_bbox, image_size), "explicit"

    mode = (source_mode or "auto").lower()
    if mode in ("grid", "grid_only", "tile_grid"):
        return _fallback_grid_bbox(image_size), "grid_only"

    if question_bbox is not None:
        qx, qy, qw, qh = question_bbox
        if cell_size is None:
            # Current collector: 3*117 + 2*2 = 355 inside a 375px image.
            cell_size = 117 if img_w >= 355 else max(1, int((img_w - 2 * gap) / 3))
        grid_w = 3 * int(cell_size) + 2 * int(gap)
        grid_h = grid_w
        if grid_w > img_w:
            grid_w = img_w
            grid_h = min(grid_h, img_h)
        x = int(round((img_w - grid_w) / 2))
        y = int(qy + qh + question_grid_gap)
        if y + grid_h > img_h:
            y = max(0, img_h - grid_h)
        return _clamp_bbox((x, y, grid_w, grid_h), image_size), "question_match"

    if mode == "auto":
        return _fallback_grid_bbox(image_size), "auto_grid_only_fallback"

    raise ValueError("question image was not found in assembled image")


def _slice_tiles(image: Image.Image, grid_bbox: BBox, gap: int) -> List[Dict[str, Any]]:
    x, y, w, h = grid_bbox
    cell_w = (w - 2 * gap) / 3.0
    cell_h = (h - 2 * gap) / 3.0
    tiles: List[Dict[str, Any]] = []
    for idx in range(9):
        row, col = divmod(idx, 3)
        x1 = int(round(x + col * (cell_w + gap)))
        y1 = int(round(y + row * (cell_h + gap)))
        x2 = int(round(x1 + cell_w))
        y2 = int(round(y1 + cell_h))
        crop = image.crop((x1, y1, x2, y2))
        tiles.append({
            "number": idx + 1,
            "index": idx,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "image": crop,
        })
    return tiles


def _as_targets(target: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if target is None:
        return []
    if isinstance(target, str):
        return [target]
    return [str(x) for x in target if str(x).strip()]


def _norm_text(value: Any) -> str:
    return "".join(str(value).lower().split())


def _target_terms(targets: List[str], target_aliases: Optional[Dict[str, Sequence[str]]]) -> List[str]:
    terms: List[str] = []
    for target in targets:
        if target not in terms:
            terms.append(target)
        for alias in (target_aliases or {}).get(target, []):
            if alias not in terms:
                terms.append(str(alias))
    return terms


def _class_matches(class_name: str, terms: List[str], match_mode: str) -> bool:
    if not terms:
        return False
    cls = _norm_text(class_name)
    mode = (match_mode or "exact_or_contains").lower()
    for term in terms:
        t = _norm_text(term)
        if not t:
            continue
        if mode == "exact" and cls == t:
            return True
        if mode == "contains" and (t in cls or cls in t):
            return True
        if mode == "exact_or_contains" and (cls == t or t in cls or cls in t):
            return True
    return False


def _detect_tiles(model: Any, tiles: List[Dict[str, Any]], conf: float, iou: float) -> List[Dict[str, Any]]:
    images = [tile["image"].convert("RGB") for tile in tiles]
    try:
        results = model(images, verbose=False, conf=conf, iou=iou)
    except TypeError:
        results = model(images, verbose=False)

    all_tiles: List[Dict[str, Any]] = []
    for tile, result in zip(tiles, results):
        detections: List[Dict[str, Any]] = []
        names = getattr(result, "names", {}) or {}
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            for box in boxes:
                coords = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                score = float(box.conf[0]) if getattr(box, "conf", None) is not None else None
                detections.append({
                    "className": str(names.get(cls_id, cls_id)),
                    "classId": cls_id,
                    "score": round(score, 6) if score is not None else None,
                    "bbox": [round(float(v), 2) for v in coords],
                })
        all_tiles.append({
            "number": tile["number"],
            "index": tile["index"],
            "bbox": tile["bbox"],
            "detections": detections,
        })
    return all_tiles


def solve_grid_select(
    manager: Any,
    question_base64: str,
    grid_base64: str,
    target: Optional[Union[str, Sequence[str]]] = None,
    yolo_model_path: str = "",
    use_gpu: bool = False,
    return_detail: bool = False,
    conf: float = 0.25,
    iou: float = 0.7,
    question_match_threshold: float = 0.45,
    source_mode: str = "auto",
    grid_bbox: Optional[Union[str, Sequence[int], Sequence[float]]] = None,
    cell_size: Optional[int] = 117,
    gap: int = 2,
    question_grid_gap: int = 12,
    target_aliases: Optional[Dict[str, Sequence[str]]] = None,
    match_mode: str = "exact_or_contains",
):
    """Select 3x3 tile numbers whose YOLO detections match target.

    Args:
        question_base64: Clean question image. In current collector this is
            output/images/{sampleId}/question_raw.png.
        grid_base64: Usually an assembled image that contains the question and
            the 3x3 grid. In `source_mode='grid'`, it can be a pure grid image.
        target: Class name or class names to select. If omitted, detailed mode
            returns detections only.
        yolo_model_path: Custom YOLO model path for grid objects.
        source_mode: 'auto' (default), 'assembled', or 'grid'.
        grid_bbox: Optional explicit x,y,w,h in grid_base64 coordinates.
    """
    question_image = decode_base64_to_image(question_base64).convert("RGB") if question_base64 else None
    assembled_image = decode_base64_to_image(grid_base64).convert("RGB")

    parsed_grid_bbox = _parse_bbox(grid_bbox)
    question_bbox: Optional[BBox] = None
    question_match: Dict[str, Any] = {"found": False, "reason": "not_attempted"}
    mode = (source_mode or "auto").lower()
    if question_image is not None and parsed_grid_bbox is None and mode not in ("grid", "grid_only", "tile_grid"):
        question_bbox, question_match = _find_question_bbox(
            assembled_image,
            question_image,
            threshold=question_match_threshold,
        )
        if question_bbox is None and mode == "assembled":
            detail = {
                "status": "question_not_found",
                "selected": [],
                "questionMatch": question_match,
                "imageSize": [assembled_image.width, assembled_image.height],
            }
            if return_detail:
                return detail
            raise ValueError("question image was not found in assembled image")

    inferred_grid_bbox, layout_source = _infer_grid_bbox(
        (assembled_image.width, assembled_image.height),
        question_bbox,
        mode,
        parsed_grid_bbox,
        cell_size,
        int(gap),
        int(question_grid_gap),
    )
    tiles = _slice_tiles(assembled_image, inferred_grid_bbox, int(gap))

    detail: Dict[str, Any] = {
        "status": "ok",
        "selected": [],
        "target": target,
        "sourceMode": source_mode,
        "layoutSource": layout_source,
        "imageSize": [assembled_image.width, assembled_image.height],
        "questionMatch": question_match,
        "questionBBox": list(question_bbox) if question_bbox else None,
        "gridBBox": list(inferred_grid_bbox),
        "gap": int(gap),
        "tiles": [{k: v for k, v in tile.items() if k != "image"} for tile in tiles],
    }

    if not yolo_model_path:
        detail["status"] = "missing_yolo_model"
        if return_detail:
            return detail
        raise ValueError("yolo_model_path is required for Grid_Select")

    model = manager.get_yolo_model(yolo_model_path, use_gpu)
    tile_results = _detect_tiles(model, tiles, conf=conf, iou=iou)
    targets = _as_targets(target)
    terms = _target_terms(targets, target_aliases)

    selected: List[int] = []
    for tile in tile_results:
        if any(_class_matches(det.get("className", ""), terms, match_mode) for det in tile["detections"]):
            selected.append(int(tile["number"]))

    detail["selected"] = selected
    detail["targets"] = targets
    detail["targetTerms"] = terms
    detail["tiles"] = tile_results
    return detail if return_detail else selected
