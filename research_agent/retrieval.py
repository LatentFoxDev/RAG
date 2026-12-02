"""Deterministic lexical retrieval that preserves the supplied evidence verbatim."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

from research_agent.learning.model import FEATURE_NAMES, LinearRanker, load_ranker

_CJK = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+$")
_TOKENS = re.compile(
    r"(?<![a-z0-9_])c(?:\+\+|#)(?![a-z0-9_+#])|"
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+"
    r"|[^\W_\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+",
    re.UNICODE,
)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def tokenize(text: str) -> list[str]:
    """Unicode words plus CJK characters/bigrams; no external dictionary/model."""
    tokens = []
    for part in _TOKENS.findall(normalize_text(text)):
        if _CJK.fullmatch(part):
            tokens.extend(part)
            tokens.extend(part[index : index + 2] for index in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens


@dataclass(frozen=True)
class LexicalTerms:
    counts: Mapping[str, int]
    title_terms: set[str]
    length: int
    unique_count: int


class LexicalScorer(Protocol):
    def assert_matches(self, chunks: list[dict]) -> None: ...

    def feature_rows(self, query: str, chunks: list[dict]) -> tuple[list[float], list[list[float]]]: ...


def lexical_terms(chunk: dict) -> LexicalTerms:
    title = tokenize(chunk.get("title", ""))
    counts = Counter(title)
    counts.update(tokenize(chunk["text"]))
    return LexicalTerms(counts, set(title), counts.total(), len(counts))


def feature_rows(query: str, chunks: list[dict]) -> tuple[list[float], list[list[float]]]:
    """Compute full-corpus BM25 and features for standalone retrieval and training."""
    stats = [lexical_terms(chunk) for chunk in chunks]
    frequency = Counter(term for item in stats for term in item.counts)
    return score_lexical_terms(query, chunks, stats, frequency)


def score_lexical_terms(
    query: str, chunks: list[dict], stats: list[LexicalTerms], frequency: Mapping[str, int]
) -> tuple[list[float], list[list[float]]]:
    query_terms = set(tokenize(query))
    count = len(chunks)
    average_length = max(sum(item.length for item in stats) / count, 1.0) if count else 1.0
    inverse_df = {
        term: math.log1p((count - frequency[term] + 0.5) / (frequency[term] + 0.5))
        for term in query_terms
        if term in frequency
    }
    normalized_query = normalize_text(query)
    scores, rows = [], []
    for chunk, item in zip(chunks, stats, strict=True):
        matched = sorted(query_terms & item.counts.keys())
        length_penalty = 1.5 * (1 - 0.75 + 0.75 * item.length / average_length)
        score = sum(
            inverse_df[term] * item.counts[term] * 2.5 / (item.counts[term] + length_penalty)
            for term in matched
        )
        rows.append(
            [
                math.log1p(score),
                len(matched) / max(1, len(query_terms)),
                len(matched) / max(1, item.unique_count),
                len(query_terms & item.title_terms) / max(1, len(query_terms)),
                float(bool(normalized_query) and normalized_query in normalize_text(chunk["text"])),
                math.log1p(item.length),
            ]
        )
        scores.append(float(score))
    return scores, rows


class LexicalSnapshot:
    """In-memory fixed corpus statistics for repeat queries, never a persistent index.

    Copying and comparing the entire record prevents reusing statistics after
    source text or provenance metadata is changed. Returned candidates still
    come from the caller's original validated records.
    """

    def __init__(self, chunks: list[dict]):
        rank_chunks("", chunks)
        self._records = deepcopy(chunks)
        self._stats = [lexical_terms(chunk) for chunk in self._records]
        self._frequency = Counter(term for item in self._stats for term in item.counts)

    def assert_matches(self, chunks: list[dict]) -> None:
        if chunks != self._records:
            raise ValueError("语料或来源信息已变化，请重新构建词面快照")

    def feature_rows(self, query: str, chunks: list[dict]):
        self.assert_matches(chunks)
        return score_lexical_terms(query, chunks, self._stats, self._frequency)


def rank_chunks(
    query: str,
    chunks: list[dict],
    limit: int = 8,
    ranker_path: str | None = None,
    *,
    snapshot: LexicalScorer | None = None,
) -> list[dict]:
    """Rank stored chunks, keeping IDs, locators and source text unchanged.

    No lexical overlap means no evidence is returned. A configured but invalid
    model raises a clear error instead of silently pretending it is loaded.
    """
    if not isinstance(query, str):
        raise ValueError("检索问题必须是文本")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("检索数量必须是 1 至 100 的整数")
    model = load_ranker(ranker_path) if ranker_path else None
    seen = set()
    for chunk in chunks:
        if (
            not isinstance(chunk, dict)
            or any(
                not isinstance(chunk.get(key), str) or not chunk[key].strip()
                for key in ("id", "document_id", "text", "locator")
            )
            or not isinstance(chunk.get("title"), str)
        ):
            raise ValueError("证据片段必须包含 id、document_id、title、text 和 locator")
        if chunk["id"] in seen:
            raise ValueError("证据片段 id 重复，请检查来源记录")
        seen.add(chunk["id"])
    if not query.strip() or not chunks:
        return []
    if model and model.version == 2:
        policy = model.metadata["retrieval"]
        if policy["embedding"] is not None:
            raise ValueError("此联合排序模型需要匹配的 Embedding；请通过混合检索调用")
        pool = candidate_pool(
            query, chunks, candidate_limit=policy["candidate_limit"], rrf_k=policy["rrf_k"], snapshot=snapshot
        )
        return rank_pool(pool, limit, "linear", model, policy["rerank_limit"])
    baseline, rows = snapshot.feature_rows(query, chunks) if snapshot else feature_rows(query, chunks)
    scored = [
        {**chunk, "score": float(model.score(row) if model else score)}
        for chunk, score, row in zip(chunks, baseline, rows, strict=True)
        if score > 0.0
    ]
    return sorted(scored, key=lambda row: (-row["score"], row["id"]))[:limit]


def candidate_pool(
    query: str,
    chunks: list[dict],
    semantic_scores: list[float] | None = None,
    *,
    candidate_limit: int = 100,
    rrf_k: int = 60,
    snapshot: LexicalScorer | None = None,
    semantic_lookup: Callable[[list[str]], Mapping[str, float]] | None = None,
) -> list[dict]:
    """Compute all features on the full supplied corpus, never the judged subset.

    The same function is used by evaluation, training and online inference.
    Only actual positive-score channel candidates enter the union. A database
    lookup supplies semantic top-K and cosine scores for BM25 candidates.
    """
    rank_chunks("", chunks)  # Validate provenance without selecting candidates.
    if not isinstance(query, str):
        raise ValueError("检索问题必须是文本")
    if type(candidate_limit) is not int or not 1 <= candidate_limit <= 100:
        raise ValueError("candidate_limit 必须为 1 至 100")
    if type(rrf_k) is not int or not 1 <= rrf_k <= 1000:
        raise ValueError("rrf_k 必须为 1 至 1000")
    if semantic_scores is not None and (
        len(semantic_scores) != len(chunks)
        or any(
            isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not -1 <= s <= 1
            for s in semantic_scores
        )
    ):
        raise ValueError("语义分数必须与完整语料一一对应且为有限余弦值")
    if snapshot is not None:
        snapshot.assert_matches(chunks)
    if not query.strip() or not chunks:
        return []
    lexical, features = snapshot.feature_rows(query, chunks) if snapshot else feature_rows(query, chunks)

    def ranks(scores):
        order = sorted(
            (i for i, score in enumerate(scores) if score > 0), key=lambda i: (-scores[i], chunks[i]["id"])
        )[:candidate_limit]
        return {i: rank for rank, i in enumerate(order, 1)}

    lexical_ranks = ranks(lexical)
    if semantic_lookup is not None:
        found = semantic_lookup([chunks[i]["id"] for i in lexical_ranks])
        semantic_scores = [found.get(chunk["id"], 0.0) for chunk in chunks]
    semantic_ranks = ranks(semantic_scores) if semantic_scores is not None else {}
    result = []
    for i in lexical_ranks.keys() | semantic_ranks.keys():
        lr, sr = lexical_ranks.get(i), semantic_ranks.get(i)
        lrr, srr = 1 / (rrf_k + lr) if lr else 0.0, 1 / (rrf_k + sr) if sr else 0.0
        semantic = semantic_scores[i] if semantic_scores is not None else 0.0
        result.append(
            {
                **chunks[i],
                "score": lrr + srr,
                "fusion_score": lrr + srr,
                "semantic_score": semantic,
                "bm25_score": lexical[i],
                "bm25_rank": lr,
                "semantic_rank": sr,
                "_features": features[i]
                + [
                    semantic,
                    float(semantic_scores is not None),
                    lrr,
                    srr,
                    lrr + srr,
                    float(lr is not None),
                    float(sr is not None),
                ],
            }
        )
    return sorted(result, key=lambda row: (-row["fusion_score"], row["id"]))


def rank_pool(
    pool: list[dict],
    limit: int,
    mode: str = "rrf",
    model: LinearRanker | None = None,
    rerank_limit: int | None = None,
    *,
    include_features: bool = False,
    query: str | None = None,
) -> list[dict]:
    """Rank the actual retrieved pool; never inject labels or unseen positives."""
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("排名数量必须为 1 至 200")
    if mode not in {"bm25", "vector", "rrf", "linear"}:
        raise ValueError("未知检索模式")
    if mode == "linear" and model is None:
        raise ValueError("linear 模式必须提供排序模型")
    eligible = list(pool)
    if mode == "linear":
        if type(rerank_limit) is not int or not 1 <= rerank_limit <= 200:
            raise ValueError("必须显式提供重排候选数量")
        eligible = eligible[:rerank_limit]
    legacy_features = None
    if mode == "linear" and model.version == 1:
        if not isinstance(query, str):
            raise ValueError("v1 混合重排需要原问题以保持候选池统计口径")
        _, legacy_features = feature_rows(query, eligible)
    result = []
    for index, row in enumerate(eligible):
        if mode == "bm25" and row["bm25_rank"] is None:
            continue
        if mode == "vector" and row["semantic_rank"] is None:
            continue
        values = row["_features"]
        score = (
            model.score(values if model.version == 2 else legacy_features[index])
            if mode == "linear"
            else row[{"bm25": "bm25_score", "vector": "semantic_score", "rrf": "fusion_score"}[mode]]
        )
        method = {"bm25": "bm25", "vector": "vector", "rrf": "hybrid_rrf", "linear": "hybrid_rrf_linear"}[
            mode
        ]
        if mode == "linear" and model.version == 2 and model.metadata["retrieval"]["embedding"] is None:
            method = "bm25_joint"
        result.append(
            {
                **{k: v for k, v in row.items() if include_features or k != "_features"},
                "score": float(score),
                "retrieval_method": method,
            }
        )
    return sorted(
        result, key=lambda row: (-row["score"], -row["fusion_score"] if mode == "linear" else 0, row["id"])
    )[:limit]


__all__ = ["FEATURE_NAMES", "feature_rows", "load_ranker", "normalize_text", "rank_chunks", "tokenize"]
