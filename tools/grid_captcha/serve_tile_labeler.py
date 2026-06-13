#!/usr/bin/env python3
# coding: utf-8
"""Local browser labeler for 3x3 grid tile recognition.

This tool stores only human-confirmed positive tile clicks and propagates those
confirmed class names by exact imageId. It does not invent labels, bbox data,
mock data, or model training artifacts.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path("/Users/zest/myworks/AntiCAP").resolve()
HTML_PATH = Path(__file__).resolve().with_name("tile_labeler.html")
DEFAULT_INDEX = PROJECT_ROOT / "work/grid_tile_recognition/tile_index.json"
DEFAULT_LABELS = PROJECT_ROOT / "work/grid_tile_recognition/tile_labels.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def default_labels() -> dict:
    return {
        "samples": {},
        "imageIdLabels": {},
    }


def normalize_labels(data: dict) -> dict:
    """Keep the top-level shape requested by the labeling plan."""
    if not isinstance(data, dict):
        data = {}
    data.setdefault("samples", {})
    data.setdefault("imageIdLabels", {})
    return data


def load_labels(path: Path) -> dict:
    if path.exists():
        return normalize_labels(read_json(path))
    return default_labels()


def is_under_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


class TileLabelerState:
    def __init__(self, index_path: Path, labels_path: Path):
        self.index_path = index_path.resolve()
        self.labels_path = labels_path.resolve()
        if not is_under_project(self.index_path) or not is_under_project(self.labels_path):
            raise ValueError("index/labels path must be under %s" % PROJECT_ROOT)
        self.index = read_json(self.index_path)
        self.labels = load_labels(self.labels_path)
        self.allowed_paths = self._collect_allowed_paths()

    def _collect_allowed_paths(self) -> set:
        allowed = set()
        for sample in self.index.get("samples", {}).values():
            for key in ("questionImage", "questionRawImage", "assembledImage", "labelJson"):
                value = sample.get(key)
                if value:
                    path = Path(value).resolve()
                    if is_under_project(path):
                        allowed.add(str(path))
            for tile in sample.get("tiles", []):
                value = tile.get("path")
                if value:
                    path = Path(value).resolve()
                    if is_under_project(path):
                        allowed.add(str(path))
        for image_item in self.index.get("imageIds", {}).values():
            value = image_item.get("representativePath")
            if value:
                path = Path(value).resolve()
                if is_under_project(path):
                    allowed.add(str(path))
            for occurrence in image_item.get("occurrences", []):
                for key in ("path", "questionRawImage", "assembledImage"):
                    value = occurrence.get(key)
                    if value:
                        path = Path(value).resolve()
                        if is_under_project(path):
                            allowed.add(str(path))
        return allowed

    def reload_labels(self) -> None:
        self.labels = load_labels(self.labels_path)

    def save_labels(self) -> None:
        write_json(self.labels_path, self.labels)

    def sample_order(self) -> list:
        rows = []
        for sample_id, sample in sorted(self.index.get("samples", {}).items()):
            parsed = sample.get("parsedQuestion", {})
            target = parsed.get("targetNormalized") or parsed.get("target") or ""
            sample_label = self.labels.get("samples", {}).get(sample_id, {})
            positives = sample_label.get("positiveTiles", [])
            rows.append(
                {
                    "sampleId": sample_id,
                    "questionDescription": sample.get("questionDescription", ""),
                    "target": target,
                    "saved": bool(sample_label),
                    "positiveCount": len(positives) if isinstance(positives, list) else 0,
                }
            )
        return rows

    def label_stats(self) -> dict:
        samples = self.labels.get("samples", {})
        image_labels = self.labels.get("imageIdLabels", {})
        class_counts: Dict[str, int] = {}
        for item in image_labels.values():
            cls = str(item.get("className") or "")
            if cls:
                class_counts[cls] = class_counts.get(cls, 0) + 1
        return {
            "labeledSamples": len(samples),
            "confirmedImageIds": len(image_labels),
            "classDistribution": [
                {"className": k, "count": v}
                for k, v in sorted(class_counts.items(), key=lambda x: (-x[1], x[0]))
            ],
            "labelsPath": str(self.labels_path),
        }

    def get_sample(self, sample_id: str) -> Optional[dict]:
        sample = self.index.get("samples", {}).get(sample_id)
        if not sample:
            return None
        # JSON round-trip gives the frontend a detached copy.
        sample = json.loads(json.dumps(sample, ensure_ascii=False))
        existing_sample_label = self.labels.get("samples", {}).get(sample_id)
        image_labels = self.labels.get("imageIdLabels", {})
        propagated = {}
        for tile in sample.get("tiles", []):
            image_id = tile.get("imageId")
            if image_id in image_labels:
                propagated[str(tile.get("tileNumber"))] = image_labels[image_id]
        return {
            "sample": sample,
            "sampleLabel": existing_sample_label,
            "propagatedTileLabels": propagated,
        }

    def save_sample_label(self, payload: dict) -> dict:
        sample_id = str(payload.get("sampleId") or "").strip()
        if sample_id not in self.index.get("samples", {}):
            raise ValueError("unknown sampleId: %s" % sample_id)
        sample = self.index["samples"][sample_id]
        parsed = sample.get("parsedQuestion", {})
        target = str(payload.get("target") or parsed.get("targetNormalized") or parsed.get("target") or sample.get("questionDescription") or "").strip()
        if not target:
            raise ValueError("empty target")

        positive_tiles = sorted(set(int(x) for x in payload.get("positiveTiles", []) if 1 <= int(x) <= 9))
        negative_tiles = [n for n in range(1, 10) if n not in positive_tiles]
        tile_by_number = {int(t["tileNumber"]): t for t in sample.get("tiles", [])}

        # Re-saving the same sample must retract imageId propagation that came
        # from earlier clicks in this sample; otherwise deselected tiles would
        # keep stale confirmed labels forever. Labels from other samples are left
        # untouched and continue to propagate by exact imageId.
        previous_label = self.labels.get("samples", {}).get(sample_id, {})
        previous_positive_tiles = set()
        if isinstance(previous_label.get("positiveTiles"), list):
            previous_positive_tiles = set(int(x) for x in previous_label.get("positiveTiles", []) if 1 <= int(x) <= 9)
        current_positive_tiles = set(positive_tiles)
        for tile_number in previous_positive_tiles - current_positive_tiles:
            tile = tile_by_number.get(tile_number)
            if not tile:
                continue
            image_id = str(tile.get("imageId") or "")
            existing = self.labels["imageIdLabels"].get(image_id)
            if existing and existing.get("sourceSampleId") == sample_id:
                self.labels["imageIdLabels"].pop(image_id, None)

        for tile_number in positive_tiles:
            tile = tile_by_number.get(tile_number)
            if not tile:
                continue
            image_id = str(tile.get("imageId") or "")
            self.labels["imageIdLabels"][image_id] = {
                "className": target,
                "sourceSampleId": sample_id,
                "confirmed": True,
            }

        self.labels["samples"][sample_id] = {
            "questionDescription": sample.get("questionDescription", ""),
            "parsedQuestion": parsed,
            "positiveTiles": positive_tiles,
            "negativeTiles": negative_tiles,
            "target": target,
        }
        self.save_labels()
        return {
            "ok": True,
            "sampleId": sample_id,
            "positiveTiles": positive_tiles,
            "negativeTiles": negative_tiles,
            "target": target,
            "propagatedCount": len(positive_tiles),
            "labelStats": self.label_stats(),
        }


class TileLabelerRequestHandler(BaseHTTPRequestHandler):
    server_version = "AntiCAPTileLabeler/1.0"
    state = None  # type: TileLabelerState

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
        try:
            if parsed.path in {"/", "/index.html", "/tile-labeler"}:
                self._send_bytes(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                return
            if parsed.path == "/healthz":
                self._send_json(200, {"ok": True})
                return
            if parsed.path == "/api/state":
                self.state.reload_labels()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "indexPath": str(self.state.index_path),
                        "indexStats": self.state.index.get("stats", {}),
                        "samples": self.state.sample_order(),
                        "labelStats": self.state.label_stats(),
                    },
                )
                return
            if parsed.path == "/api/sample":
                query = parse_qs(parsed.query)
                sample_id = query.get("sampleId", [""])[0]
                item = self.state.get_sample(sample_id)
                if item is None:
                    self._send_json(404, {"ok": False, "error": "sample not found"})
                    return
                self._send_json(200, {"ok": True, **item})
                return
            if parsed.path == "/api/image":
                query = parse_qs(parsed.query)
                raw_path = unquote(query.get("path", [""])[0])
                path = Path(raw_path).resolve()
                if str(path) not in self.state.allowed_paths:
                    self._send_json(403, {"ok": False, "error": "path is not in tile index allowlist"})
                    return
                if not path.exists() or not path.is_file():
                    self._send_json(404, {"ok": False, "error": "image file not found"})
                    return
                content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                self._send_bytes(200, path.read_bytes(), content_type)
                return
            self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc), "traceback": traceback.format_exc()})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/save-sample":
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.state.reload_labels()
            result = self.state.save_sample_label(payload)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"ok": False, "error": str(exc), "traceback": traceback.format_exc()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve local grid tile labeler")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--labels", default=str(DEFAULT_LABELS))
    args = parser.parse_args()

    state = TileLabelerState(Path(args.index), Path(args.labels))
    TileLabelerRequestHandler.state = state
    server = ThreadingHTTPServer((args.host, args.port), TileLabelerRequestHandler)
    url = "http://%s:%d/" % (args.host, args.port)
    print("AntiCAP grid tile labeler: %s" % url)
    print("index: %s" % state.index_path)
    print("labels: %s" % state.labels_path)
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
