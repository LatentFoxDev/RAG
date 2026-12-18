"""Optional embedding API, content-addressed cache and hybrid retrieval.

No client means no network. Embeddings rank stored text; they never generate it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import uuid
from ipaddress import IPv6Address, ip_address
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from research_agent.learning.model import load_ranker
from research_agent.lexical_index import IndexedLexicalQuery
from research_agent.long_text_embeddings import LONG_MODEL_ID
from research_agent.retrieval import LexicalScorer, candidate_pool, channel_ranks, rank_chunks, rank_pool

if TYPE_CHECKING:
    from .text_vectors import TextVectorIndex

MAX_EMBEDDING_DIMENSION = 65_536
MAX_RESPONSE_BYTES = 32 * 1024 * 1024


class EmbeddingError(RuntimeError):
    """User-facing errors without URLs, API keys or provider response bodies."""


def _is_loopback(hostname: str) -> bool:
    hostname = hostname.removesuffix(".")
    try:
        address = ip_address(hostname)
    except ValueError:
        return hostname == "localhost"
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _vector(value) -> list[float]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_EMBEDDING_DIMENSION:
        raise EmbeddingError("Embedding 向量为空或维度超出限制")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise EmbeddingError("Embedding 向量包含非数值")
    try:
        values = [float(item) for item in value]
        norm = math.hypot(*values)
    except (OverflowError, ValueError) as exc:
        raise EmbeddingError("Embedding 向量数值溢出") from exc
    if not all(math.isfinite(item) for item in values) or not math.isfinite(norm) or norm == 0:
        raise EmbeddingError("Embedding 向量包含 NaN、Infinity 或全零值")
    # Keep cached unit vectors bit-stable instead of repeatedly normalizing them.
    return values if math.isclose(norm, 1.0, rel_tol=1e-12) else [item / norm for item in values]


class AsyncEmbeddingClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", *, timeout: float = 45.0):
        try:
            parsed = urlsplit(base_url)
        except ValueError as exc:
            raise ValueError("Embedding API 地址无效") from exc
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Embedding API 需要不含认证信息、查询参数的 HTTP(S) 地址")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding 模型名称不能为空")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Embedding timeout 必须为有限正数")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._loopback = _is_loopback(parsed.hostname)

    @property
    def endpoint(self) -> str:
        return self.base_url + "/embeddings"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) > 64 or any(
            not isinstance(text, str) or not text.strip() or len(text) > 100_000 for text in texts
        ):
            raise EmbeddingError("每批 Embedding 需要 1 至 64 条非空文本，每条最多 100000 字符")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            # A direct transport skips proxy discovery while retaining the client's CA settings.
            transport = httpx.AsyncHTTPTransport() if self._loopback else None
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=False, transport=transport
            ) as session:
                response = await session.post(
                    self.endpoint,
                    headers=headers,
                    json={"model": self.model, "input": texts, "encoding_format": "float"},
                )
        except httpx.RequestError as exc:
            raise EmbeddingError("Embedding API 网络连接失败或超时，请检查服务配置") from exc
        if response.status_code != 200:
            if response.status_code == 400 and self.model == LONG_MODEL_ID and self._loopback:
                raise EmbeddingError("本地长文本向量输入无效或超过窗口上限，请检查输入或缩短文本。")
            raise EmbeddingError(f"Embedding API 返回 HTTP {response.status_code}，未生成检索结果")
        if len(response.content) > MAX_RESPONSE_BYTES:
            raise EmbeddingError("Embedding API 响应超过大小限制")
        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingError("Embedding API 未返回有效 JSON") from exc
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("Embedding API 返回的向量数量不匹配")
        ordered = [None] * len(texts)
        for row in data:
            if not isinstance(row, dict) or type(row.get("index")) is not int:
                raise EmbeddingError("Embedding API 返回的 index 无效")
            index = row["index"]
            if not 0 <= index < len(texts) or ordered[index] is not None:
                raise EmbeddingError("Embedding API 返回的 index 重复或越界")
            ordered[index] = _vector(row.get("embedding"))
        if len({len(vector) for vector in ordered}) != 1:
            raise EmbeddingError("Embedding API 返回了不一致的向量维度")
        return ordered


def _cache_identity(client: AsyncEmbeddingClient, text: str) -> dict:
    return {
        "version": 1,
        "endpoint": client.endpoint,
        "model": client.model,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def _read_cache_entry(path: Path, identity: dict) -> list[float]:
    try:
        with path.open("rb") as stream:
            payload = stream.read(MAX_RESPONSE_BYTES + 1)
        if len(payload) > MAX_RESPONSE_BYTES:
            raise EmbeddingError("Embedding 缓存文件过大")
        stored = json.loads(payload)
        if not isinstance(stored, dict) or any(stored.get(name) != value for name, value in identity.items()):
            raise EmbeddingError("Embedding 缓存身份不匹配，请移除损坏缓存后重试")
        return _vector(stored.get("embedding"))
    except (ValueError, OSError, UnicodeError) as exc:
        raise EmbeddingError("Embedding 缓存读取失败，请移除损坏缓存后重试") from exc


def embedding_batch_size(client: AsyncEmbeddingClient) -> int:
    # Windowed CPU models may require smaller requests to meet the timeout.
    return 8 if client.model == LONG_MODEL_ID else 64


def _cache_path(cache: Path, identity: dict) -> Path:
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    return cache / f"{key}.json"


def legacy_cached_embedding(text: str, client: AsyncEmbeddingClient, cache: Path) -> list[float] | None:
    identity = _cache_identity(client, text)
    path = _cache_path(cache, identity)
    return _read_cache_entry(path, identity) if path.is_file() else None


async def cached_embeddings(
    texts: list[str],
    client: AsyncEmbeddingClient,
    cache_dir: str | Path,
) -> list[list[float]]:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    vectors, misses = {}, {}
    keys = []
    for text in texts:
        identity = _cache_identity(client, text)
        path = _cache_path(cache, identity)
        key = path.stem
        keys.append(key)
        if key in vectors or key in misses:
            continue
        if path.exists():
            vectors[key] = _read_cache_entry(path, identity)
        else:
            misses[key] = (text, identity)
    missing_items = list(misses.items())
    batch_size = embedding_batch_size(client)
    for start in range(0, len(missing_items), batch_size):
        batch = missing_items[start : start + batch_size]
        received = await client.embed([value[0] for _, value in batch])
        for (key, (_, identity)), vector in zip(batch, received, strict=True):
            path = cache / f"{key}.json"
            temporary = cache / f".{key}.{uuid.uuid4().hex}.tmp"
            try:
                temporary.write_text(
                    json.dumps({**identity, "embedding": vector}, allow_nan=False), encoding="utf-8"
                )
                try:
                    # A hard link publishes a complete temporary file atomically
                    # while refusing to replace another process's cache entry.
                    os.link(temporary, path)
                    vectors[key] = vector
                except FileExistsError:
                    vectors[key] = _read_cache_entry(path, identity)
                except OSError as exc:
                    raise EmbeddingError(
                        "无法原子发布 Embedding 缓存；请使用支持硬链接的本地文件系统"
                    ) from exc
            finally:
                temporary.unlink(missing_ok=True)
    result = [vectors[key] for key in keys]
    if len({len(vector) for vector in result}) > 1:
        raise EmbeddingError("Embedding 缓存与模型维度不一致；模型升级后请清理该缓存")
    return result


class EmbeddingCorpusSnapshot:
    """Reuse validated document vectors within one corpus experiment only."""

    def __init__(self, chunks, client, cache_dir):
        from copy import deepcopy

        self._records = deepcopy(chunks)
        self._client = client
        self._identity = embedding_identity(client)
        self._cache_dir = Path(cache_dir).resolve()
        self._documents = None

    async def vectors(self, query, chunks, client, cache_dir):
        if chunks != self._records:
            raise ValueError("语料或来源信息已变化，请重新构建向量快照")
        if (
            client is not self._client
            or embedding_identity(client) != self._identity
            or Path(cache_dir).resolve() != self._cache_dir
        ):
            raise EmbeddingError("Embedding 客户端、模型或缓存目录已变化，请重新构建向量快照")
        if self._documents is None:
            values = await cached_embeddings(
                [query] + [chunk["title"] + "\n" + chunk["text"] for chunk in chunks], client, cache_dir
            )
            if chunks != self._records or embedding_identity(client) != self._identity:
                raise EmbeddingError("向量读取期间语料或模型配置发生变化")
            # Publish only after the existing function has checked the whole batch.
            self._documents = tuple(tuple(vector) for vector in values[1:])
            return values
        query_vector = (await cached_embeddings([query], client, cache_dir))[0]
        if chunks != self._records or embedding_identity(client) != self._identity:
            raise EmbeddingError("向量读取期间语料或模型配置发生变化")
        if self._documents and len(query_vector) != len(self._documents[0]):
            raise EmbeddingError("Embedding 缓存与模型维度不一致；模型升级后请清理该缓存")
        return [query_vector, *self._documents]


async def retrieve_pool(
    query: str,
    chunks: list[dict] | IndexedLexicalQuery,
    client: AsyncEmbeddingClient | None,
    cache_dir: str | Path,
    *,
    candidate_limit: int = 100,
    rrf_k: int = 60,
    snapshot: LexicalScorer | None = None,
    embedding_snapshot: EmbeddingCorpusSnapshot | None = None,
    vector_index: TextVectorIndex | None = None,
    project_id: str | None = None,
) -> list[dict]:
    """Full-corpus candidates and features shared by serving and offline experiments."""
    if not isinstance(chunks, IndexedLexicalQuery):
        rank_chunks("", chunks)
        if snapshot is not None:
            snapshot.assert_matches(chunks)
    if not isinstance(query, str):
        raise ValueError("检索问题必须是文本")
    if type(candidate_limit) is not int or not 1 <= candidate_limit <= 100:
        raise ValueError("candidate_limit 必须为 1 至 100")
    if type(rrf_k) is not int or not 1 <= rrf_k <= 1000:
        raise ValueError("rrf_k 必须为 1 至 1000")
    if not query.strip() or not chunks:
        return []
    if isinstance(chunks, IndexedLexicalQuery):
        if query != chunks.query:
            raise ValueError("检索问题已变化，请重新读取倒排索引")
        if client is not None and vector_index is None:
            raise ValueError("在线向量检索需要 SQLite 索引")
        lexical_ranks = channel_ranks(chunks.scores, candidate_limit)
        scores = (
            await vector_index.score_candidates(chunks, client, candidate_limit, list(lexical_ranks))
            if client is not None
            else None
        )
        return await asyncio.to_thread(chunks.pool, lexical_ranks, scores, candidate_limit, rrf_k)
    if client is not None and vector_index is not None:
        if project_id is None or embedding_snapshot is not None:
            raise ValueError("在线向量检索需要课题和 SQLite 索引")
        return await vector_index.retrieve(
            project_id, query, chunks, client, candidate_limit, rrf_k, snapshot=snapshot
        )
    scores = None
    if embedding_snapshot is not None and client is None:
        raise EmbeddingError("向量快照需要对应的 Embedding 客户端")
    if client is not None:
        vectors = (
            await embedding_snapshot.vectors(query, chunks, client, cache_dir)
            if embedding_snapshot is not None
            else await cached_embeddings(
                [query] + [chunk["title"] + "\n" + chunk["text"] for chunk in chunks], client, cache_dir
            )
        )
        scores = [
            max(-1.0, min(1.0, sum(a * b for a, b in zip(vectors[0], vector, strict=True))))
            for vector in vectors[1:]
        ]
    return candidate_pool(
        query, chunks, scores, candidate_limit=candidate_limit, rrf_k=rrf_k, snapshot=snapshot
    )


def embedding_identity(client: AsyncEmbeddingClient | None) -> dict | None:
    return {"endpoint": client.endpoint, "model": client.model} if client is not None else None


async def hybrid_retrieve(
    query: str,
    chunks: list[dict] | IndexedLexicalQuery,
    client: AsyncEmbeddingClient | None,
    limit: int,
    cache_dir: str | Path,
    ranker_path: str | None = None,
    *,
    snapshot: LexicalScorer | None = None,
    vector_index: TextVectorIndex | None = None,
    project_id: str | None = None,
) -> list[dict]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("检索数量必须是 1 至 100 的整数")
    model = load_ranker(ranker_path) if ranker_path else None
    if model and model.version == 2:
        policy = model.metadata["retrieval"]
        if policy["embedding"] != embedding_identity(client):
            raise EmbeddingError("联合排序模型的 Embedding 指纹与当前配置不匹配，请使用原模型配置或重新训练")
        pool = await retrieve_pool(
            query,
            chunks,
            client,
            cache_dir,
            candidate_limit=policy["candidate_limit"],
            rrf_k=policy["rrf_k"],
            snapshot=snapshot,
            vector_index=vector_index,
            project_id=project_id,
        )
        return rank_pool(pool, limit, "linear", model, policy["rerank_limit"])
    if client is None:
        if isinstance(chunks, IndexedLexicalQuery):
            return await asyncio.to_thread(chunks.rank_bm25, limit, model)
        return rank_chunks(query, chunks, limit=limit, ranker_path=ranker_path, snapshot=snapshot)
    pool = await retrieve_pool(
        query, chunks, client, cache_dir, snapshot=snapshot, vector_index=vector_index, project_id=project_id
    )
    return rank_pool(
        pool, limit, "linear" if model else "rrf", model, min(200, max(20, limit * 4)), query=query
    )
