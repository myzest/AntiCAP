# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

AntiCAP (v3.3.5) is a Python CAPTCHA-solving library that uses ML models to solve 11 CAPTCHA types: OCR, math, icon/text detection and click-order, gap/shadow sliders, image similarity, single/double rotation. Published on PyPI as `AntiCAP`.

## Commands

```bash
# Install (development)
pip install -e .

# Install from PyPI (Tsinghua mirror)
pip install AntiCAP -i https://pypi.tuna.tsinghua.edu.cn/simple

# Build for distribution
python setup.py sdist bdist_wheel
```

Python >=3.8, 64-bit required. Core dependencies: `numpy<2.0.0`, `onnxruntime`, `opencv-python~=3.4`, `ultralytics`, `Pillow`, `scipy`, `torch`, `requests`.

## Architecture

```
AntiCAP/
├── __init__.py            # Exports: Handler, AntiCAPException
├── core.py                # Handler class — the sole public API, 12 methods
├── utils/
│   ├── manager.py         # ModelManager: model download, ONNX/YOLO session caching
│   ├── common.py          # base64→PIL/OpenCV, image resizing, CRNN CTC decode
│   └── exceptions.py      # AntiCAPException (empty subclass of Exception)
├── modules/
│   ├── ocr.py             # solves OCR captchas via [Dddd]-OCR.onnx (CRNN)
│   ├── math_solver.py     # solves math captchas via [AntiCAP]-CRNN_Math.onnx (CRNN + eval)
│   ├── detection.py       # detects icons/text with YOLO .pt models, returns class+bbox
│   ├── click.py           # order-click captchas: YOLO detection + Siamese similarity + Hungarian matching
│   ├── slider.py          # gap slider (Canny + TM_CCOEFF_NORMED) / shadow slider (pixel diff)
│   ├── similarity.py      # Siamese-ResNet18.onnx: Euclidean distance → similarity score
│   └── rotation.py        # single: RotNetR.onnx angle prediction / double: annulus template matching
└── AntiCAP-Models/        # 7 model files auto-downloaded on first use
```

### Key design decisions

- **All public API methods accept base64-encoded image strings**, never file paths. Callers must read files and encode to base64 themselves.
- **ModelManager caches ONNX/YOLO sessions** by `(path, use_gpu)` key; models are singletons across the Handler lifetime.
- **Models auto-download** from `https://newark81.vip/AntiCAP-Models/` if missing, with resume support. This happens on `Handler()` init.
- **Every model-using method supports custom model paths** (`.pt` for YOLO, `.onnx` for CRNN/Siamese/Rotation). Custom Siamese models must embed `mean`/`std` metadata in the ONNX file.
- **No GPU by default** — every method has a `use_gpu: bool = False` parameter. GPU support exists but is opt-in.
- **Slider fallback**: `Slider_Match` tries alpha-channel extraction first; if that fails, falls back to treating the image as a simple target via recursion.
- **Click-order matching** uses the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) for globally optimal icon/text matching between prompt and target images.

### Model inventory

| File | Format | Used By |
|------|--------|---------|
| `[Dddd]-OCR.onnx` | ONNX (CRNN) | `OCR()` |
| `[Dddd]-CharSets.txt` | Text (charset) | `OCR()` |
| `[AntiCAP]-CRNN_Math.onnx` | ONNX (CRNN) | `Math()` |
| `[AntiCAP]-Detection_Icon-YOLO.pt` | YOLO | `Detection_Icon()`, `ClickIcon_Order()` |
| `[AntiCAP]-Detection_Text-YOLO.pt` | YOLO | `Detection_Text()`, `ClickText_Order()` |
| `[AntiCAP]-Siamese-ResNet18.onnx` | ONNX (Siamese) | `ClickIcon_Order()`, `ClickText_Order()`, `Compare_Image_Similarity()` |
| `[AntiCAP]-Rotation-RotNetR.onnx` | ONNX (RotNet) | `Single_Rotate()` |

### Notebooks

There is a `book/` (or similar) directory not tracked in the Python package. Check for Jupyter notebooks used for model training or experimentation.

### No test suite

This project has no test suite, no CI configuration, and no linting setup. There are no `.github/`, `.cursor/`, or Copilot configuration files.
