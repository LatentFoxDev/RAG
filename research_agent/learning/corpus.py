"""Separate corpus, queries and human judgments for corpus-wide experiments."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from research_agent.retrieval import normalize_text, rank_chunks
from research_agent.semantic import AsyncEmbeddingClient, EmbeddingError, _vector

MAX_FILE_BYTES = 64 * 1024 * 1024


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("实验 JSON 包含重复字段")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("实验 JSON 不能包含 NaN 或 Infinity")


def read_json(path: Path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"实验文件超过 64 MiB：{path.name}")
    return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"实验文件超过 64 MiB：{path.name}")
    result = []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            if not isinstance(row, dict):
                raise ValueError("需要 JSON 对象")
        except ValueError as exc:
            raise ValueError(f"{path.name} 第 {number} 行不是有效 JSON 对象") from exc
        result.append(row)
    return result


def canonical_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


@dataclass
class CorpusDataset:
    chunks: list[dict]
    queries: list[dict]
    judgments: dict[str, dict[str, float | None]]
    fingerprint: str
    corpus_fingerprint: str
    provenance: dict
    groups: dict[str, str]

    def select(self, split: str | None = None) -> list[dict]:
        return [q for q in self.queries if split is None or q["split"] == split]


def load_corpus_dataset(directory: str | Path) -> CorpusDataset:
    root = Path(directory)
    chunks = read_jsonl(root / "corpus.jsonl")
    if not chunks:
        raise ValueError("整库语料不能为空")
    rank_chunks("", chunks)
    source_families = {}
    for chunk in chunks:
        if "source_group" in chunk and (
            not isinstance(chunk["source_group"], str) or not chunk["source_group"].strip()
        ):
            raise ValueError("source_group 必须是非空文本")
        if "source_group" in chunk:
            previous = source_families.setdefault(chunk["document_id"], chunk["source_group"])
            if previous != chunk["source_group"]:
                raise ValueError("同一 document_id 的 source_group 冲突，请先统一来源家族")
    chunks.sort(key=lambda row: row["id"])
    by_chunk = {c["id"]: c for c in chunks}
    queries = read_jsonl(root / "queries.jsonl")
    by_query = {}
    for q in queries:
        if any(not isinstance(q.get(k), str) or not q[k].strip() for k in ("query_id", "query", "split")):
            raise ValueError("每个问题需要非空 query_id、query、split")
        if len(q["query"]) > 3000 or q["split"] not in {"train", "val", "test"}:
            raise ValueError("问题长度或 split 无效")
        if q["query_id"] in by_query:
            raise ValueError("query_id 重复")
        answerability = q.get("answerability", "unknown")
        if not isinstance(answerability, str) or answerability not in {
            "answerable",
            "unanswerable",
            "unknown",
        }:
            raise ValueError("answerability 无效")
        if "language" in q and (not isinstance(q["language"], str) or not q["language"].strip()):
            raise ValueError("language 必须是非空文本")
        by_query[q["query_id"]] = q
    if not queries:
        raise ValueError("查询集不能为空")
    judgments = {qid: {} for qid in by_query}
    raw_qrels = read_jsonl(root / "qrels.jsonl")
    for row in raw_qrels:
        qid, cid, label = row.get("query_id"), row.get("chunk_id"), row.get("label")
        if not isinstance(qid, str) or not isinstance(cid, str) or qid not in by_query or cid not in by_chunk:
            raise ValueError("标注引用未知 query_id 或 chunk_id")
        if "label" not in row or (
            label is not None
            and (
                isinstance(label, bool)
                or not isinstance(label, (int, float))
                or not math.isfinite(label)
                or not 0 <= label <= 3
            )
        ):
            raise ValueError("label 必须为 0 至 3 或 null（未标注）")
        if cid in judgments[qid]:
            raise ValueError("同一问题/片段标注重复，请先人工处理冲突")
        judgments[qid][cid] = None if label is None else float(label)
    # Union duplicate questions, explicit paraphrase groups and positive source families.
    # Shared negative candidates do not force all queries into one component.
    parents: dict[str, str] = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(a, b):
        left, right = find(a), find(b)
        parents[max(left, right)] = min(left, right)

    for q in queries:
        qid = q["query_id"]
        union("q:" + qid, "text:" + normalize_text(q["query"]))
        if "group_id" in q:
            if not isinstance(q["group_id"], str) or not q["group_id"].strip():
                raise ValueError("group_id 必须是文本")
            union("q:" + qid, "group:" + q["group_id"])
        sources = q.get("source_groups", [])
        if not isinstance(sources, list) or any(not isinstance(x, str) or not x.strip() for x in sources):
            raise ValueError("source_groups 必须是非空来源标识的列表")
        sources = list(sources)
        for cid, label in judgments[qid].items():
            if label is not None and label > 0:
                c = by_chunk[cid]
                sources.append(source_families.get(c["document_id"], c["document_id"]))
                union("q:" + qid, "document:" + c["document_id"])
                union("q:" + qid, "evidence-text:" + canonical_hash(normalize_text(c["text"])))
        if q.get("answerability") == "unanswerable" and any(
            label is not None and label > 0 for label in judgments[qid].values()
        ):
            raise ValueError("无答案问题不能同时标有相关证据；请复核标签")
        for source in sources:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source_group 必须是非空文本")
            union("q:" + qid, "source:" + source)
    groups = {qid: canonical_hash(find("q:" + qid))[:24] for qid in by_query}
    allocations = {}
    for q in queries:
        group = groups[q["query_id"]]
        if allocations.setdefault(group, q["split"]) != q["split"]:
            raise ValueError("来源/改写分组泄漏：同组问题跨越 train、val、test")
    provenance_path = root / "dataset.json"
    provenance = read_json(provenance_path) if provenance_path.exists() else {"kind": "unverified"}
    if (
        not isinstance(provenance, dict)
        or not isinstance(provenance.get("kind"), str)
        or provenance["kind"] not in {"real", "toy", "unverified"}
    ):
        raise ValueError("dataset.json 必须声明 kind=real/toy/unverified")
    queries.sort(key=lambda q: q["query_id"])
    return CorpusDataset(
        chunks,
        queries,
        judgments,
        canonical_hash([chunks, queries, judgments, provenance]),
        canonical_hash(chunks),
        provenance,
        groups,
    )


class RecordedEmbeddingClient(AsyncEmbeddingClient):
    """Explicit offline replay of recorded vectors; never supplies missing vectors."""

    def __init__(self, path: str | Path):
        payload = read_json(Path(path))
        if not isinstance(payload, dict) or not isinstance(payload.get("vectors"), dict):
            raise ValueError("向量记录需要 vectors 字典")
        endpoint = payload.get("endpoint", "")
        if not isinstance(endpoint, str) or not endpoint.endswith("/embeddings"):
            raise ValueError("向量记录必须保留原始 /embeddings endpoint")
        super().__init__(endpoint[: -len("/embeddings")], payload.get("model", ""))
        if payload.get("kind") not in {"recorded", "test_fixture"}:
            raise ValueError("向量记录必须注明 kind=recorded/test_fixture")
        if any(not re.fullmatch(r"[0-9a-f]{64}", key) for key in payload["vectors"]):
            raise ValueError("向量记录的键必须是原始文本的 SHA-256")
        self.vectors = {key: _vector(value) for key, value in payload["vectors"].items()}
        if len({len(v) for v in self.vectors.values()}) != 1:
            raise ValueError("向量记录为空或维度不一致")
        self.provenance = {"kind": payload["kind"], "sha256": canonical_hash(payload)}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        if any(key not in self.vectors for key in keys):
            raise EmbeddingError("离线向量记录缺少当前查询或正文，不能生成替代向量")
        return [self.vectors[key] for key in keys]
