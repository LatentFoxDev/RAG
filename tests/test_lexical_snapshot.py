import asyncio
from copy import deepcopy

import pytest

from research_agent.retrieval import LexicalSnapshot, candidate_pool, feature_rows
from research_agent.semantic import retrieve_pool


def _chunks():
    return [
        {
            "id": "a",
            "document_id": "one",
            "title": "数据库",
            "text": "数据库索引 B+ tree",
            "locator": "第 1 页",
        },
        {
            "id": "b",
            "document_id": "two",
            "title": "Graph",
            "text": "检索与 graph index",
            "locator": "第 2 页",
        },
        {"id": "c", "document_id": "three", "title": "other", "text": "unrelated", "locator": "第 3 页"},
    ]


@pytest.mark.parametrize("query", ["数据库索引", "graph index", "？？？", "missing", ""])
def test_snapshot_and_uncached_retrieval_are_exactly_identical(query):
    chunks = _chunks()
    snapshot = LexicalSnapshot(chunks)
    assert snapshot.feature_rows(query, chunks) == feature_rows(query, chunks)
    for scores in (None, [0.1, 0.9, -0.1]):
        assert candidate_pool(query, chunks, scores, snapshot=snapshot) == candidate_pool(
            query, chunks, scores
        )


@pytest.mark.parametrize("key", ["text", "title", "locator", "document_id", "id"])
def test_snapshot_rejects_source_or_content_changes(key):
    chunks = _chunks()
    snapshot = LexicalSnapshot(chunks)
    changed = deepcopy(chunks)
    changed[0][key] += " changed"
    with pytest.raises(ValueError, match="重新构建"):
        candidate_pool("数据库", changed, snapshot=snapshot)
    with pytest.raises(ValueError, match="重新构建"):
        candidate_pool("", changed, snapshot=snapshot)
    # An independent, unchanged copy is valid.
    assert candidate_pool("数据库", deepcopy(chunks), snapshot=snapshot)


def test_snapshot_rejects_reordered_or_removed_documents_before_embedding(tmp_path):
    chunks = _chunks()
    snapshot = LexicalSnapshot(chunks)

    class NoCalls:
        async def embed(self, texts):
            raise AssertionError("stale snapshot must fail before provider call")

    for changed in (chunks[::-1], chunks[:-1]):
        with pytest.raises(ValueError, match="重新构建"):
            asyncio.run(retrieve_pool("query", changed, NoCalls(), tmp_path, snapshot=snapshot))


def test_duplicate_or_missing_provenance_cannot_enter_snapshot():
    chunks = _chunks()
    with pytest.raises(ValueError, match="重复"):
        LexicalSnapshot(chunks + [chunks[0]])
    del chunks[0]["locator"]
    with pytest.raises(ValueError, match="片段"):
        LexicalSnapshot(chunks)
