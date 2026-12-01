"""Lazy local CrossEncoder inference; never downloads a model or executes remote code."""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from research_agent.retrieval import rank_chunks

MAX_CANDIDATES = 100
MAX_QUERY_CHARS = 4_000
MAX_TEXT_CHARS = 20_000
MAX_TOTAL_CHARS = 500_000
_CACHE_LOCK = threading.RLock()


def _identity_scores(value):
    """Keep the raw logits used by the QASPER reranking experiments."""
    return value


def _raw_activation():
    try:
        import torch
    except ImportError:
        # Lightweight test doubles do not require the optional training dependency.
        return _identity_scores
    return torch.nn.Identity()


class NeuralRankerError(RuntimeError):
    """Readable local-inference error; original provider errors stay out of responses."""


@dataclass
class _ModelHandle:
    model: object
    lock: threading.Lock = field(default_factory=threading.Lock)


def _checkpoint(model_path: str) -> tuple[str, tuple, int]:
    try:
        path = Path(model_path).resolve(strict=True)
        if not path.is_dir():
            raise NeuralRankerError("CrossEncoder 路径必须是本地训练 checkpoint 目录")
        config_path = path / "config.json"
        with config_path.open("rb") as stream:
            payload = stream.read(1_048_577)
        if len(payload) > 1_048_576:
            raise NeuralRankerError("CrossEncoder config.json 超过大小限制")
        config = json.loads(payload)
        if not isinstance(config, dict):
            raise NeuralRankerError("CrossEncoder config.json 必须是 JSON 对象")
        weight_files = list(path.glob("*.safetensors"))
        if not weight_files:
            raise NeuralRankerError("本地 CrossEncoder 缺少 safetensors 权重；不接受 pickle 权重")
        files = sorted(
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix in (".json", ".safetensors", ".txt", ".model")
        )
        if len(files) > 512:
            raise NeuralRankerError("CrossEncoder checkpoint 文件过多")
        signature = tuple((item.name, item.stat().st_size, item.stat().st_mtime_ns) for item in files)
        # Bound compute while respecting short-context architectures. Tokenizer
        # limits saved during training are also honored when they are smaller.
        limits = [512]
        max_positions = config.get("max_position_embeddings")
        if type(max_positions) is int and max_positions > 0:
            limits.append(max_positions)
        tokenizer_path = path / "tokenizer_config.json"
        if tokenizer_path.exists():
            with tokenizer_path.open("rb") as stream:
                tokenizer_payload = stream.read(1_048_577)
            if len(tokenizer_payload) > 1_048_576:
                raise NeuralRankerError("CrossEncoder tokenizer_config.json 超过大小限制")
            tokenizer = json.loads(tokenizer_payload)
            if not isinstance(tokenizer, dict):
                raise NeuralRankerError("CrossEncoder tokenizer_config.json 无效")
            tokenizer_limit = tokenizer.get("model_max_length")
            if type(tokenizer_limit) is int and tokenizer_limit > 0:
                limits.append(tokenizer_limit)
        max_length = min(limits)
        if max_length < 8:
            raise NeuralRankerError("CrossEncoder 上下文长度配置无效")
    except (OSError, ValueError, UnicodeError) as exc:
        raise NeuralRankerError("无法读取本地 CrossEncoder checkpoint，请检查路径与 JSON 配置") from exc
    return str(path), signature, max_length


@lru_cache(maxsize=2)
def _load_model(path: str, device: str, signature: tuple, max_length: int) -> _ModelHandle:
    # signature intentionally participates in the cache key to detect updates.
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise NeuralRankerError("缺少 CrossEncoder 推理依赖，请安装项目的 [training] extra") from exc
    try:
        model = CrossEncoder(
            path,
            num_labels=1,
            device=device,
            max_length=max_length,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
    except Exception as exc:
        raise NeuralRankerError("本地 CrossEncoder 加载失败，请检查 checkpoint、依赖与设备") from exc
    return _ModelHandle(model)


def clear_model_cache() -> None:
    """Release cached handles, e.g. after an explicit model configuration change."""
    with _CACHE_LOCK:
        _load_model.cache_clear()


def rerank_local(
    query: str,
    chunks: list[dict],
    model_path: str,
    limit: int = 8,
    device: str = "cpu",
) -> list[dict]:
    pairs = _prepare_pairs(query, chunks, limit)
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::\d{1,2})?", device):
        raise ValueError("CrossEncoder device 只支持 cpu、cuda 或 cuda:N")
    if not pairs:
        return []
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("必须指定本地 CrossEncoder checkpoint 路径")
    path, signature, max_length = _checkpoint(model_path)
    with _CACHE_LOCK:
        handle = _load_model(path, device, signature, max_length)
    try:
        # Concurrent workbench runs share the model, but not mutable inference.
        with handle.lock:
            predictions = handle.model.predict(
                pairs,
                batch_size=8,
                show_progress_bar=False,
                convert_to_numpy=True,
                convert_to_tensor=False,
                activation_fn=_raw_activation(),
            )
    except Exception as exc:
        raise NeuralRankerError("CrossEncoder 推理失败，请检查模型输入和设备资源") from exc
    return _rank_scores(chunks, predictions, limit, f"CrossEncoder ({Path(path).name})")


def _prepare_pairs(query: str, chunks: list[dict], limit: int) -> list[tuple[str, str]]:
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"CrossEncoder 问题必须是最多 {MAX_QUERY_CHARS} 字符的文本")
    if not isinstance(chunks, list) or len(chunks) > MAX_CANDIDATES:
        raise ValueError(f"CrossEncoder 每次最多重排 {MAX_CANDIDATES} 个候选片段")
    # Validates stable IDs, evidence text, locators and limit without retrieval.
    rank_chunks("", chunks, limit=limit)
    if any(len(chunk["text"]) > MAX_TEXT_CHARS or len(chunk["title"]) > 2_000 for chunk in chunks):
        raise ValueError("CrossEncoder 片段或标题过长，请先分块")
    if sum(len(chunk["text"]) + len(chunk["title"]) for chunk in chunks) > MAX_TOTAL_CHARS:
        raise ValueError("CrossEncoder 候选总文本超过 500000 字符限制")
    if not query.strip() or not chunks:
        return []
    return [(query, chunk["title"] + "\n" + chunk["text"]) for chunk in chunks]


def _rank_scores(chunks: list[dict], predictions, limit: int, model_identity: str) -> list[dict]:
    values = predictions.tolist() if hasattr(predictions, "tolist") else predictions
    if not isinstance(values, (list, tuple)) or len(values) != len(chunks):
        raise NeuralRankerError("CrossEncoder 输出形状无效，需要每个候选一个分数")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise NeuralRankerError("CrossEncoder 输出必须是一维数值分数")
    try:
        scores = [float(value) for value in values]
    except (OverflowError, ValueError) as exc:
        raise NeuralRankerError("CrossEncoder 输出分数溢出") from exc
    if not all(math.isfinite(score) for score in scores):
        raise NeuralRankerError("CrossEncoder 输出包含 NaN 或 Infinity")
    ranked = [
        {
            **chunk,
            "score": score,
            "neural_score": score,
            "neural_model": model_identity,
            "retrieval_method": f"{chunk['retrieval_method']}+cross_encoder"
            if chunk.get("retrieval_method")
            else "cross_encoder",
        }
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    return sorted(ranked, key=lambda row: (-row["score"], row["id"]))[:limit]


def rerank_remote(query: str, chunks: list[dict], url: str, token: str, limit: int = 8) -> list[dict]:
    """Score a complete text candidate set through an authenticated loopback tunnel."""
    import httpx

    pairs = _prepare_pairs(query, chunks, limit)
    if not pairs:
        return []
    parsed = urlparse(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
        or not token
    ):
        raise NeuralRankerError("远程文字重排需要本机隧道地址和访问令牌。")
    payload = {"query": {"text": query}, "documents": [{"text": text} for _, text in pairs]}
    try:
        with httpx.Client(timeout=180, trust_env=False) as client:
            response = client.post(
                f"{url.rstrip('/')}/score", json=payload, headers={"Authorization": f"Bearer {token}"}
            )
            response.raise_for_status()
            body = response.json()
        identity = body.get("model") if isinstance(body, dict) else None
        if not isinstance(identity, str) or not 1 <= len(identity) <= 200:
            raise ValueError("invalid model identity")
        return _rank_scores(chunks, body.get("scores"), limit, f"{identity}（远程服务）")
    except NeuralRankerError:
        raise
    except (httpx.HTTPError, ValueError, TypeError, OSError) as exc:
        raise NeuralRankerError("远程文字重排失败，请检查 SSH 隧道、令牌和服务器。") from exc
