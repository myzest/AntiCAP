#!/usr/bin/env python3
# coding: utf-8
"""Local web test page for Grid_Question_OCR image uploads."""

from __future__ import annotations

import argparse
import base64
import json
from email.parser import BytesParser
from email.policy import default as email_policy
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from AntiCAP import Handler  # noqa: E402

HTML_PATH = Path(__file__).resolve().with_name("question_ocr_test.html")
_handler: Optional[Handler] = None


def get_handler() -> Handler:
    global _handler
    if _handler is None:
        _handler = Handler(show_banner=False)
    return _handler


def as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


class QuestionOCRRequestHandler(BaseHTTPRequestHandler):
    server_version = "AntiCAPQuestionOCRTest/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: dict) -> None:
        self._send_bytes(status, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html", "/question-ocr"}:
            self._send_bytes(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if parsed.path == "/healthz":
            self._send_json(200, {"ok": True})
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/grid-question-ocr":
            self._send_json(404, {"ok": False, "error": "not found"})
            return

        try:
            query = parse_qs(parsed.query)
            content_type = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length", "0"))

            image_bytes = b""
            filename = ""
            model_path = query.get("question_ocr_model_path", [""])[0].strip() or None
            if model_path and model_path.lower() == "rapidocr":
                model_path = None
            charset_path = query.get("charset_path", [""])[0].strip() or None
            if not model_path:
                charset_path = None
            use_gpu = as_bool(query.get("use_gpu", ["false"])[0])

            if content_type.startswith("multipart/form-data"):
                body = self.rfile.read(length)
                message = BytesParser(policy=email_policy).parsebytes(
                    b"Content-Type: " + content_type.encode("utf-8") + b"\r\n\r\n" + body
                )
                fields = {}
                for part in message.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    if not name:
                        continue
                    part_filename = part.get_filename()
                    payload = part.get_payload(decode=True) or b""
                    if part_filename is not None:
                        fields[name] = {"filename": part_filename, "bytes": payload}
                    else:
                        charset = part.get_content_charset() or "utf-8"
                        fields[name] = payload.decode(charset, errors="replace")

                file_item = fields.get("image")
                if not isinstance(file_item, dict):
                    self._send_json(400, {"ok": False, "error": "missing form file field: image"})
                    return
                image_bytes = file_item["bytes"]
                filename = file_item["filename"] or "uploaded_image"
                model_path = (str(fields.get("question_ocr_model_path") or model_path or "")).strip() or None
                if model_path and model_path.lower() == "rapidocr":
                    model_path = None
                charset_path = (str(fields.get("charset_path") or charset_path or "")).strip() or None
                if not model_path:
                    charset_path = None
                use_gpu = as_bool(fields.get("use_gpu") or str(use_gpu))
            elif content_type.startswith("application/json"):
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                raw_base64 = str(payload.get("image_base64", ""))
                if "," in raw_base64:
                    raw_base64 = raw_base64.split(",", 1)[1]
                image_bytes = base64.b64decode(raw_base64)
                filename = str(payload.get("filename", "json_image"))
                model_path = payload.get("question_ocr_model_path") or model_path
                if model_path and str(model_path).lower() == "rapidocr":
                    model_path = None
                charset_path = payload.get("charset_path") or charset_path
                if not model_path:
                    charset_path = None
                use_gpu = bool(payload.get("use_gpu", use_gpu))
            else:
                self._send_json(415, {"ok": False, "error": "use multipart/form-data or application/json"})
                return

            if not image_bytes:
                self._send_json(400, {"ok": False, "error": "empty image"})
                return

            question_base64 = base64.b64encode(image_bytes).decode("ascii")
            result = get_handler().Grid_Question_OCR(
                question_base64,
                question_ocr_model_path=model_path,
                charset_path=charset_path,
                return_detail=True,
                use_gpu=use_gpu,
            )
            self._send_json(200, {
                "ok": True,
                "filename": filename,
                "bytes": len(image_bytes),
                "result": result,
            })
        except Exception as exc:  # Keep local test tool debuggable.
            self._send_json(500, {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a local Grid_Question_OCR upload test page")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), QuestionOCRRequestHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"AntiCAP Grid_Question_OCR test page: {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
