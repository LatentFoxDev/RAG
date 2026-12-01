"""Private loopback-only inference service for the project's multimodal reranker."""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import math
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

from PIL import Image, UnidentifiedImageError

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_BODY_BYTES = 85 * 1024 * 1024
MAX_TEXT_CHARS = 5000
MAX_DOCUMENTS = 4


def _decode_input(value, *, max_text_chars=MAX_TEXT_CHARS, allow_image=True):
    if not isinstance(value, dict) or not set(value).issubset({"text", "image_base64"}):
        raise ValueError("invalid input")
    result = {}
    if "text" in value:
        if not isinstance(value["text"], str) or len(value["text"]) > max_text_chars:
            raise ValueError("invalid text")
        if value["text"]:
            result["text"] = value["text"]
    if "image_base64" in value:
        if not allow_image:
            raise ValueError("images are not accepted by the text reranker")
        encoded = value["image_base64"]
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("invalid image")
        try:
            raw = base64.b64decode(encoded, validate=True)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("image too large")
            with Image.open(BytesIO(raw)) as image:
                if (
                    image.format not in ("PNG", "JPEG", "WEBP")
                    or getattr(image, "n_frames", 1) != 1
                    or image.width * image.height > MAX_IMAGE_PIXELS
                ):
                    raise ValueError("unsupported image")
                image.load()
                result["image"] = image.convert("RGB")
        except (binascii.Error, UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ValueError("invalid image") from exc
    if not result:
        raise ValueError("empty input")
    return result


def make_server(
    reranker,
    token: str,
    port: int = 8894,
    *,
    max_documents=MAX_DOCUMENTS,
    max_text_chars=MAX_TEXT_CHARS,
    max_body_bytes=MAX_BODY_BYTES,
    allow_image=True,
):
    """Create a loopback service; the caller owns serve_forever/server_close."""
    if len(token) < 16 or not token.isascii() or any(char.isspace() for char in token):
        raise ValueError("service token must contain at least 16 non-whitespace ASCII characters")
    if (
        not 1 <= max_documents <= 100
        or not 1 <= max_text_chars <= 22001
        or not 1 <= max_body_bytes <= MAX_BODY_BYTES
    ):
        raise ValueError("invalid service limits")
    model_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format, *_args):
            # Neither documents nor credentials should enter access logs.
            pass

        def _json(self, code, body):
            data = json.dumps(body, allow_nan=False, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authenticated(self):
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            expected = f"Bearer {token}".encode("ascii")
            if not hmac.compare_digest(supplied, expected):
                self._json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self._authenticated():
                return
            if self.path != "/health":
                self._json(404, {"error": "not found"})
                return
            # Readiness means the service is reachable; inference still loads the model lazily.
            self._json(200, {"status": "ready", "model_loaded": bool(getattr(reranker, "model", None))})

        def do_POST(self):
            if not self._authenticated():
                return
            if self.path != "/score":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 < length <= max_body_bytes or self.headers.get("Transfer-Encoding"):
                    raise ValueError("invalid length")
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("invalid content type")
                payload = json.loads(self.rfile.read(length))
                if (
                    not isinstance(payload, dict)
                    or set(payload) != {"query", "documents"}
                    or not isinstance(payload["documents"], list)
                    or not 1 <= len(payload["documents"]) <= max_documents
                ):
                    raise ValueError("invalid payload")
                query = _decode_input(
                    payload["query"], max_text_chars=max_text_chars, allow_image=allow_image
                )
                documents = [
                    _decode_input(item, max_text_chars=max_text_chars, allow_image=allow_image)
                    for item in payload["documents"]
                ]
            except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "invalid request"})
                return
            try:
                with model_lock:
                    raw_scores = reranker.predict(query, documents)
                if len(raw_scores) != len(documents) or any(
                    isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
                    for score in raw_scores
                ):
                    raise ValueError("invalid scores")
                identity = getattr(reranker, "identity", "unknown")
                if not isinstance(identity, str) or not 1 <= len(identity) <= 200:
                    identity = "unknown"
                self._json(200, {"scores": [float(score) for score in raw_scores], "model": identity})
            except Exception:
                self._json(503, {"error": "reranking unavailable"})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    from .multimodal_reranker import MultimodalRerankerError, QwenVLReranker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--adapter-dir", help="可选：本地 LoRA 适配器目录")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--batch-size", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--quantization", choices=("none", "nf4"), default="none")
    args = parser.parse_args()
    if not re.fullmatch(r"cpu|cuda(?::\d{1,2})?", args.device) or not 1 <= args.port <= 65535:
        parser.error("invalid device or port")
    token = os.environ.get("RESEARCH_RERANK_SERVICE_TOKEN", "")
    try:
        server = make_server(
            QwenVLReranker(
                args.model_dir, args.device, args.batch_size, args.adapter_dir, quantization=args.quantization
            ),
            token,
            args.port,
        )
    except (ValueError, OSError, MultimodalRerankerError) as exc:
        parser.exit(2, f"无法启动多模态重排服务：{exc}\n")
    print(f"多模态重排服务仅监听 127.0.0.1:{args.port}；模型将在首次请求时加载。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
