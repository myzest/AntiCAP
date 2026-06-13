# coding=utf-8
"""Question image OCR for generic grid CAPTCHA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ..utils.common import decode_base64_to_image


class QuestionCRNN(torch.nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d((2, 2)),
            torch.nn.Conv2d(32, 64, 3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d((2, 2)),
            torch.nn.Conv2d(64, 128, 3, padding=1),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(128, 128, 3, padding=1),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d((2, 1)),
            torch.nn.Conv2d(128, 256, 3, padding=1),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(inplace=True),
        )
        self.rnn = torch.nn.LSTM(256, hidden_size, num_layers=2, bidirectional=True, dropout=0.1)
        self.fc = torch.nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x).mean(dim=2)
        sequence = features.permute(2, 0, 1)
        output, _ = self.rnn(sequence)
        return self.fc(output)


def _decode_ctc_torch(logits: torch.Tensor, charset: List[str], blank_id: int = 0) -> str:
    seq = logits.argmax(dim=2).detach().cpu()[:, 0].tolist()
    return _decode_ctc_sequence(seq, charset, blank_id)


def _decode_ctc_numpy(logits: np.ndarray, charset: List[str], blank_id: int = 0) -> str:
    seq = np.argmax(logits, axis=2)[:, 0].tolist()
    return _decode_ctc_sequence(seq, charset, blank_id)


def _decode_ctc_sequence(seq: List[int], charset: List[str], blank_id: int = 0) -> str:
    chars = []
    prev = blank_id
    for idx in seq:
        if idx != blank_id and idx != prev:
            chars.append(charset[idx])
        prev = idx
    return "".join(chars)


def _clean_rapidocr_text(text: str) -> str:
    """Keep the semantic content needed by current Chinese question images."""
    text = str(text or "")
    return "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff" or ch.isdigit())


def _get_device(use_gpu: bool):
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if use_gpu and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_question_model(manager, model_path: str, use_gpu: bool) -> Tuple[QuestionCRNN, Dict, torch.device]:
    if not model_path:
        raise ValueError("question_ocr_model_path is required")
    key = ("grid_question_ocr", model_path, use_gpu)
    if key in manager.models:
        model, meta, device = manager.models[key]
        return model, meta, device

    device = _get_device(use_gpu)
    checkpoint = torch.load(model_path, map_location=device)
    meta = checkpoint["meta"]
    model = QuestionCRNN(num_classes=len(meta["charset"]), hidden_size=int(meta.get("hidden_size", 128))).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    manager.models[key] = (model, meta, device)
    return model, meta, device


def _preprocess(image: Image.Image, meta: Optional[Dict] = None) -> np.ndarray:
    meta = meta or {}
    image = image.convert("L")
    image_height = int(meta.get("image_height", 48))
    max_width = int(meta.get("max_width", 384))
    ratio = image_height / max(1, image.height)
    width = min(max_width, max(8, int(round(image.width * ratio))))
    image = image.resize((width, image_height), Image.Resampling.LANCZOS)
    data = np.asarray(image, dtype=np.float32) / 255.0
    data = (data - 0.5) / 0.5
    return data[None, None, :, :].astype(np.float32)


def _load_charset(manager, charset_path: str) -> List[str]:
    charset = manager.get_charset(charset_path)
    if charset and charset[0] == "<blank>":
        charset = [""] + list(charset[1:])
    return charset


def _solve_with_onnx(manager, image: Image.Image, model_path: str, charset_path: str, use_gpu: bool, return_detail: bool):
    if not model_path:
        raise ValueError("question_ocr_model_path is required for ONNX backend")
    if not charset_path:
        raise ValueError("charset_path is required for ONNX backend")

    charset = _load_charset(manager, charset_path)
    session = manager.get_onnx_session(model_path, use_gpu)
    input_name = session.get_inputs()[0].name
    tensor = _preprocess(image)
    logits = session.run(None, {input_name: tensor})[0]
    text = _decode_ctc_numpy(logits, charset, blank_id=0)
    if return_detail:
        return {
            "text": text,
            "method": "onnx_crnn_ctc",
            "modelPath": model_path,
            "charsetPath": charset_path,
            "imageSize": [image.width, image.height],
            "inputShape": list(tensor.shape),
            "charsetSize": len(charset),
        }
    return text


def _extract_rapidocr_text(result):
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if txts:
        text = "".join(str(item) for item in txts)
        score = float(scores[0]) if scores else None
        return text, score, {"txts": list(txts), "scores": list(scores) if scores else None}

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
            score = sum(scores_list) / len(scores_list) if scores_list else None
            return "".join(texts), score, {"word_results": repr(word_results)}

    return "", None, {"repr": repr(result)}


def _get_rapidocr_engine(manager):
    key = "grid_question_rapidocr"
    if key in manager.models:
        return manager.models[key]

    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise ImportError("Grid_Question_OCR 默认使用 RapidOCR，请先安装：pip install rapidocr") from exc

    engine = RapidOCR()
    manager.models[key] = engine
    return engine


def _solve_with_rapidocr(manager, image: Image.Image, return_detail: bool, use_gpu: bool = False):
    engine = _get_rapidocr_engine(manager)
    rgb = np.asarray(image.convert("RGB"))
    result = engine(rgb, use_det=False, use_cls=False, use_rec=True)
    raw_text, score, raw = _extract_rapidocr_text(result)
    text = _clean_rapidocr_text(raw_text)
    if return_detail:
        return {
            "text": text,
            "rawText": raw_text,
            "method": "rapidocr_rec",
            "imageSize": [image.width, image.height],
            "score": score,
            "requestedUseGpu": bool(use_gpu),
            "useGpu": False,
            "useDet": False,
            "useCls": False,
            "cleanRule": "keep_chinese_and_digits",
            "raw": raw,
        }
    return text


def _similarity_fingerprint(image: Image.Image, width: int, height: int) -> np.ndarray:
    image = image.convert("L").resize((width, height), Image.Resampling.LANCZOS)
    arr = np.array(image, dtype=np.float32) / 255.0
    arr = (arr - float(arr.mean())) / (float(arr.std()) + 1e-6)
    return arr.reshape(-1)


def _solve_with_similarity_index(manager, image: Image.Image, index_path: str, return_detail: bool):
    key = ("grid_question_similarity_index", index_path)
    if key in manager.models:
        index = manager.models[key]
    else:
        index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        manager.models[key] = index
    width, height = int(index["width"]), int(index["height"])
    query = _similarity_fingerprint(image, width, height)
    qn = np.linalg.norm(query) + 1e-6
    matches = []
    for item in index.get("items", []):
        vec = np.array(item["fingerprint"], dtype=np.float32)
        score = float(np.dot(query, vec) / (qn * (np.linalg.norm(vec) + 1e-6)))
        matches.append({
            "text": item.get("text", ""),
            "score": round(score, 6),
            "sampleId": item.get("sampleId", ""),
            "image": item.get("image", ""),
        })
    matches.sort(key=lambda x: x["score"], reverse=True)
    text = matches[0]["text"] if matches else ""
    if return_detail:
        return {
            "text": text,
            "method": "similarity_index",
            "modelPath": index_path,
            "imageSize": [image.width, image.height],
            "matches": matches[:5],
        }
    return text


def solve_grid_question_ocr(
    manager,
    question_base64: str,
    question_ocr_model_path: str = None,
    charset_path: str = None,
    use_gpu: bool = False,
    return_detail: bool = False,
):
    # 兼容旧位置参数：solve_grid_question_ocr(manager, b64, model_path, use_gpu, return_detail)
    if isinstance(charset_path, bool):
        legacy_use_gpu = charset_path
        legacy_return_detail = use_gpu if return_detail is False and isinstance(use_gpu, bool) else return_detail
        charset_path = None
        use_gpu = legacy_use_gpu
        return_detail = legacy_return_detail

    image = decode_base64_to_image(question_base64)
    model_path = question_ocr_model_path or ""

    if not model_path:
        return _solve_with_rapidocr(manager, image, return_detail, use_gpu)

    lower_model_path = str(model_path).lower()
    if lower_model_path == "rapidocr":
        return _solve_with_rapidocr(manager, image, return_detail, use_gpu)
    if lower_model_path.endswith(".json"):
        return _solve_with_similarity_index(manager, image, model_path, return_detail)
    if lower_model_path.endswith(".onnx"):
        return _solve_with_onnx(manager, image, model_path, charset_path or "", use_gpu, return_detail)

    model, meta, device = _load_question_model(manager, model_path, use_gpu)
    tensor = torch.from_numpy(_preprocess(image, meta)).to(device)
    with torch.no_grad():
        logits = model(tensor)
    text = _decode_ctc_torch(logits, meta["charset"], blank_id=int(meta.get("blank_id", 0)))
    if return_detail:
        return {
            "text": text,
            "method": "pt_crnn_ctc",
            "modelPath": model_path,
            "imageSize": [image.width, image.height],
            "charsetSize": len(meta["charset"]),
        }
    return text
