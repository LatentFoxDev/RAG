import asyncio
import hashlib
import json
from copy import deepcopy

import pytest

from research_agent.learning.evaluate_corpus import resolve_embedding_cache
from research_agent.semantic import (
    AsyncEmbeddingClient,
    EmbeddingCorpusSnapshot,
    EmbeddingError,
    retrieve_pool,
)


def chunks():
    return [
        {"id": "a", "document_id": "1", "title": "one", "text": "first body", "locator": "page 1"},
        {"id": "b", "document_id": "2", "title": "two", "text": "other body", "locator": "page 2"},
    ]


class Stub(AsyncEmbeddingClient):
    def __init__(self):
        super().__init__("https://embed.example/v1", "model")
        self.calls = []
        self.fail = False
        self.different_dimensions = False

    async def embed(self, texts):
        self.calls.append(list(texts))
        if self.fail:
            raise EmbeddingError("provider failed")
        if self.different_dimensions:
            return [[0.0, 0.0, 1.0] for _ in texts]
        return [[1.0, 0.0] if hashlib.sha256(t.encode()).digest()[0] & 1 else [0.0, 1.0] for t in texts]


def test_concurrent_cache_writers_keep_and_use_first_complete_entry(tmp_path):
    import research_agent.semantic as semantic

    async def run():
        ready = asyncio.Event()
        waiting = 0

        class Racer(Stub):
            def __init__(self, vector):
                super().__init__()
                self.vector = vector

            async def embed(self, texts):
                nonlocal waiting
                waiting += 1
                if waiting == 2:
                    ready.set()
                await ready.wait()
                return [self.vector for _ in texts]

        return await asyncio.gather(
            semantic.cached_embeddings(["same text"], Racer([1.0, 0.0]), tmp_path),
            semantic.cached_embeddings(["same text"], Racer([0.0, 1.0]), tmp_path),
        )

    first, second = asyncio.run(run())
    assert first == second
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text(encoding="utf-8"))["embedding"] == first[0]
    assert not list(tmp_path.glob("*.tmp"))


def test_racing_invalid_cache_identity_is_rejected_without_overwrite(tmp_path, monkeypatch):
    import research_agent.semantic as semantic

    def competing_writer(temporary, path):
        path.write_text(json.dumps({"endpoint": "different"}), encoding="utf-8")
        raise FileExistsError()

    monkeypatch.setattr(semantic.os, "link", competing_writer)
    with pytest.raises(EmbeddingError, match="身份不匹配"):
        asyncio.run(semantic.cached_embeddings(["same text"], Stub(), tmp_path))
    assert json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8")) == {"endpoint": "different"}
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_cache_publish_cleans_only_own_temporary(tmp_path, monkeypatch):
    import research_agent.semantic as semantic

    def fail_link(source, destination):
        raise OSError("cannot create hard links")

    monkeypatch.setattr(semantic.os, "link", fail_link)
    with pytest.raises(EmbeddingError, match="原子发布"):
        asyncio.run(semantic.cached_embeddings(["same text"], Stub(), tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_multiple_queries_match_online_and_read_documents_once(tmp_path, monkeypatch):
    import research_agent.semantic as semantic

    source = chunks()
    client = Stub()
    snapshot = EmbeddingCorpusSnapshot(source, client, tmp_path / "snapshot")
    original = semantic.cached_embeddings
    batches = []

    async def record(texts, provider, cache):
        batches.append(list(texts))
        return await original(texts, provider, cache)

    monkeypatch.setattr(semantic, "cached_embeddings", record)
    for query in ("first query", "second query", "first query"):
        optimized = asyncio.run(
            retrieve_pool(query, source, client, tmp_path / "snapshot", embedding_snapshot=snapshot)
        )
        reference = asyncio.run(retrieve_pool(query, source, client, tmp_path / "reference"))
        assert optimized == reference
    assert [len(batches[i]) for i in (0, 2, 4)] == [3, 1, 1]


def test_snapshot_validates_identity_corpus_and_cache_before_request(tmp_path):
    source = chunks()
    client = Stub()
    snapshot = EmbeddingCorpusSnapshot(source, client, tmp_path)
    changed = deepcopy(source)
    changed[0]["text"] += " changed"
    for records, provider, cache in (
        (changed, client, tmp_path),
        (source, Stub(), tmp_path),
        (source, client, tmp_path / "other"),
    ):
        with pytest.raises((ValueError, EmbeddingError)):
            asyncio.run(snapshot.vectors("query", records, provider, cache))
    client.model = "changed"
    with pytest.raises(EmbeddingError, match="模型"):
        asyncio.run(snapshot.vectors("query", source, client, tmp_path))
    assert client.calls == []


def test_failure_does_not_publish_partial_snapshot_and_dimensions_checked(tmp_path):
    source = chunks()
    client = Stub()
    snapshot = EmbeddingCorpusSnapshot(source, client, tmp_path)
    client.fail = True
    with pytest.raises(EmbeddingError, match="provider failed"):
        asyncio.run(snapshot.vectors("first", source, client, tmp_path))
    client.fail = False
    assert len(asyncio.run(snapshot.vectors("first", source, client, tmp_path))) == 3
    client.different_dimensions = True
    with pytest.raises(EmbeddingError, match="维度"):
        asyncio.run(snapshot.vectors("new query", source, client, tmp_path))


def test_explicit_cache_rejects_report_directory_and_offline_bundles(tmp_path):
    client = Stub()
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(ValueError, match="已有"):
        resolve_embedding_cache(tmp_path / "out", cache, client)
    (cache / ("a" * 64 + ".json")).write_text("{}")
    assert resolve_embedding_cache(tmp_path / "out", cache, client) == cache.resolve()
    (cache / "evaluation_report.json").write_text("{}")
    with pytest.raises(ValueError, match="报告"):
        resolve_embedding_cache(tmp_path / "out", cache, client)
    client.provenance = {"kind": "test_fixture"}
    with pytest.raises(ValueError, match="离线"):
        resolve_embedding_cache(tmp_path / "out", cache, client)
