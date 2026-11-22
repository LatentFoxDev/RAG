"""Optional loopback-only sentence embedding service; no implicit model downloads.

Run using a Python environment that already contains sentence-transformers and
PyTorch. The workbench accesses this through its existing Embedding API client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from research_agent.long_text_embeddings import (
    LONG_MODEL_ID,
    EmbeddingOutputError,
    WindowLimitError,
    encode_long_texts,
)

MODEL_ID = "paraphrase-multilingual-MiniLM-L12-v2@e8f8c211"
WEIGHT_SHA256 = "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"
MAX_BODY = 2_000_000


def load_model(directory: Path, threads: int):
    """Load local pinned weights on CPU; do not fetch or execute remote code."""
    weight = directory / "model.safetensors"
    if not weight.is_file():
        raise ValueError("本地模型目录缺少 model.safetensors，服务不会自动下载模型")
    digest = hashlib.sha256()
    with weight.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("模型权重 SHA-256 与固定版本不一致")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    model = SentenceTransformer(
        str(directory.resolve()), device="cpu", local_files_only=True, trust_remote_code=False
    )
    if model.max_seq_length != 128:
        raise ValueError("模型配置与固定版本不一致：应为 128 token 的截断上限")
    return model


def create_server(port: int, encoder):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Requests may contain private paper text; never log request bodies.
            return

        def respond(self, status, data):
            raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/health":
                return self.respond(404, {"detail": "路径不存在"})
            return self.respond(
                200,
                {
                    "status": "ok",
                    "model": MODEL_ID,
                    "device": "cpu",
                    "max_sequence_tokens": 128,
                    "truncation": "long_inputs_truncated_including_special_tokens",
                    "models": [MODEL_ID, LONG_MODEL_ID],
                },
            )

        def do_POST(self):
            if self.path != "/v1/embeddings":
                return self.respond(404, {"detail": "路径不存在"})
            try:
                size = int(self.headers.get("Content-Length", ""))
                if not 1 <= size <= MAX_BODY:
                    raise ValueError
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or set(payload) - {"model", "input", "encoding_format"}:
                    raise ValueError
                texts = payload.get("input")
                if (
                    payload.get("model") not in (MODEL_ID, LONG_MODEL_ID)
                    or payload.get("encoding_format", "float") != "float"
                ):
                    raise ValueError
                if not isinstance(texts, list) or not 1 <= len(texts) <= 64:
                    raise ValueError
                if any(not isinstance(t, str) or not t.strip() or len(t) > 100_000 for t in texts):
                    raise ValueError
            except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError):
                return self.respond(400, {"detail": "无效的模型、输入或请求格式"})
            try:
                with lock:
                    if payload["model"] == LONG_MODEL_ID:
                        vectors = encode_long_texts(encoder, texts)
                    else:
                        vectors = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                vectors = [list(map(float, row)) for row in vectors]
                if len(vectors) != len(texts) or not vectors or not vectors[0]:
                    raise ValueError
                dimension = len(vectors[0])
                if dimension > 65536 or any(
                    len(row) != dimension or not all(math.isfinite(value) for value in row) for row in vectors
                ):
                    raise ValueError
            except WindowLimitError as exc:
                return self.respond(400, {"detail": str(exc)})
            except EmbeddingOutputError as exc:
                return self.respond(500, {"detail": str(exc)})
            except Exception:
                return self.respond(500, {"detail": "本地模型推理失败，请检查模型与运行环境"})
            return self.respond(
                200,
                {
                    "object": "list",
                    "model": payload["model"],
                    "data": [
                        {"object": "embedding", "index": i, "embedding": row} for i, row in enumerate(vectors)
                    ],
                },
            )

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="本地 CPU 语义向量服务，默认只监听本机；不会下载模型")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8910)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.threads <= 16:
        parser.error("端口须为 1—65535，CPU 线程数须为 1—16")
    encoder = load_model(args.model_dir, args.threads)
    server = create_server(args.port, encoder)
    print(f"本地 Embedding 已就绪：127.0.0.1:{args.port}/v1；模型 {MODEL_ID}；CPU", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
