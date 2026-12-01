"""Serve a local text CrossEncoder on loopback for an authenticated SSH tunnel."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from .neural_ranker import (
    _CACHE_LOCK,
    MAX_CANDIDATES,
    MAX_QUERY_CHARS,
    MAX_TOTAL_CHARS,
    NeuralRankerError,
    _checkpoint,
    _load_model,
    _raw_activation,
)
from .reranker_service import make_server


class TextCrossEncoder:
    """Use the same tokenizer limit and raw scores as the local text reranker."""

    def __init__(self, model_path: str, device: str, identity: str):
        self.path, self.signature, self.max_length = _checkpoint(model_path)
        self.device, self.identity = device, identity
        self.model = None

    def predict(self, query, documents):
        text = query.get("text", "")
        if not text.strip() or len(text) > MAX_QUERY_CHARS:
            raise ValueError("invalid query")
        values = [item.get("text", "") for item in documents]
        if any(not value for value in values) or sum(map(len, values)) > MAX_TOTAL_CHARS + MAX_CANDIDATES:
            raise ValueError("invalid documents")
        try:
            with _CACHE_LOCK:
                handle = _load_model(self.path, self.device, self.signature, self.max_length)
            self.model = handle.model
            with handle.lock:
                scores = handle.model.predict(
                    [(text, value) for value in values],
                    batch_size=8,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    convert_to_tensor=False,
                    activation_fn=_raw_activation(),
                )
            return scores.tolist() if hasattr(scores, "tolist") else list(scores)
        except Exception as exc:
            raise ValueError("text reranking unavailable") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="", help="可公开展示的模型名称，不包含凭据")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8895)
    args = parser.parse_args()
    identity = args.model_name or f"CrossEncoder ({Path(args.model_dir).name})"
    if (
        not re.fullmatch(r"cpu|cuda(?::\d{1,2})?", args.device)
        or not 1 <= args.port <= 65535
        or not 1 <= len(identity) <= 200
    ):
        parser.error("invalid device, port or model name")
    token = os.environ.get("RESEARCH_RERANK_SERVICE_TOKEN", "")
    try:
        reranker = TextCrossEncoder(args.model_dir, args.device, identity)
        server = make_server(
            reranker,
            token,
            args.port,
            max_documents=MAX_CANDIDATES,
            max_text_chars=22001,
            max_body_bytes=5_000_000,
            allow_image=False,
        )
    except (NeuralRankerError, ValueError, OSError) as exc:
        parser.exit(2, f"无法启动文字重排服务：{exc}\n")
    print(f"文字重排服务仅监听 127.0.0.1:{args.port}；模型将在首次请求时加载。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
