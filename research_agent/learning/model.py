"""Safe, versioned linear weights. Loading this format never executes code."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

FEATURE_NAMES = (
    "log_bm25",
    "query_coverage",
    "document_precision",
    "title_coverage",
    "exact_phrase",
    "log_document_length",
)
MODEL_VERSION = 1
JOINT_FEATURE_NAMES = FEATURE_NAMES + (
    "semantic_cosine",
    "has_semantic",
    "bm25_rr",
    "semantic_rr",
    "rrf_score",
    "bm25_hit",
    "semantic_hit",
)
MAX_MODEL_BYTES = 1_048_576


def validate_retrieval_policy(policy: dict) -> None:
    """A v2 model pins candidate generation independently of display top-k."""
    if not isinstance(policy, dict) or set(policy) != {
        "candidate_limit",
        "rrf_k",
        "rerank_limit",
        "embedding",
        "feature_version",
    }:
        raise ValueError("联合排序模型缺少完整 retrieval 配置")
    if policy["feature_version"] != "joint-v2-corpus-bm25":
        raise ValueError("联合排序特征计算版本不兼容")
    for key, upper in (("candidate_limit", 100), ("rrf_k", 1000), ("rerank_limit", 200)):
        if type(policy[key]) is not int or not 1 <= policy[key] <= upper:
            raise ValueError(f"联合排序 {key} 超出范围")
    embedding = policy["embedding"]
    if embedding is not None:
        if not isinstance(embedding, dict) or set(embedding) != {"endpoint", "model"}:
            raise ValueError("联合排序 Embedding 指纹无效")
        if any(not isinstance(v, str) or not v.strip() or len(v) > 2000 for v in embedding.values()):
            raise ValueError("联合排序 Embedding 指纹无效")
        try:
            parsed = urlsplit(embedding["endpoint"])
        except ValueError as exc:
            raise ValueError("联合排序 Embedding 地址无效") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or not parsed.path.endswith("/embeddings")
        ):
            raise ValueError("联合排序 Embedding 地址必须是不含认证信息的 /embeddings HTTP(S) 地址")


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("模型 JSON 包含重复字段")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise ValueError("模型 JSON 包含非有限数值")


@dataclass(frozen=True)
class LinearRanker:
    weights: tuple[float, ...]
    intercept: float = 0.0
    metadata: dict = field(default_factory=dict)
    version: int = MODEL_VERSION

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES if self.version == 1 else JOINT_FEATURE_NAMES

    def __post_init__(self):
        if type(self.version) is not int or self.version not in (1, 2):
            raise ValueError("不支持此排序模型版本")
        values = (*self.weights, self.intercept)
        if len(self.weights) != len(self.feature_names) or any(
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or abs(v) > 1_000_000
            or not math.isfinite(v)
            for v in values
        ):
            raise ValueError("排序模型权重数量或数值无效")
        if not isinstance(self.metadata, dict):
            raise ValueError("排序模型 metadata 必须是对象")
        if self.version == 2:
            validate_retrieval_policy(self.metadata.get("retrieval"))

    def score(self, features: list[float]) -> float:
        if len(features) != len(self.feature_names) or not all(math.isfinite(v) for v in features):
            raise ValueError("排序特征无效")
        return sum(w * x for w, x in zip(self.weights, features, strict=True)) + self.intercept

    def as_dict(self) -> dict:
        return {
            "model_type": "pairwise_linear",
            "version": self.version,
            "features": list(self.feature_names),
            "weights": list(self.weights),
            "intercept": self.intercept,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        payload = json.dumps(self.as_dict(), ensure_ascii=False, allow_nan=False, indent=2)
        if len(payload.encode("utf-8")) > MAX_MODEL_BYTES:
            raise ValueError("排序模型过大")
        Path(path).write_text(payload + "\n", encoding="utf-8")


def load_ranker(path: str | Path) -> LinearRanker:
    """Load JSON only, with strict schema and bounded size; no pickle/joblib."""
    model_path = Path(path)
    with model_path.open("rb") as stream:
        payload = stream.read(MAX_MODEL_BYTES + 1)
    if len(payload) > MAX_MODEL_BYTES:
        raise ValueError("排序模型超过 1 MiB 限制")
    try:
        obj = json.loads(payload, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("排序模型不是有效的 UTF-8 JSON") from exc
    expected = {"model_type", "version", "features", "weights", "intercept", "metadata"}
    if not isinstance(obj, dict) or set(obj) != expected:
        raise ValueError("排序模型字段与约定不匹配")
    if obj["model_type"] != "pairwise_linear" or type(obj["version"]) is not int:
        raise ValueError("不支持此排序模型类型或版本")
    names = {1: FEATURE_NAMES, 2: JOINT_FEATURE_NAMES}.get(obj["version"])
    if names is None or obj["features"] != list(names):
        raise ValueError("排序模型版本或特征不兼容，请重新训练")
    if not isinstance(obj["weights"], list):
        raise ValueError("排序模型 weights 必须是数组")
    return LinearRanker(tuple(obj["weights"]), obj["intercept"], obj["metadata"], obj["version"])
