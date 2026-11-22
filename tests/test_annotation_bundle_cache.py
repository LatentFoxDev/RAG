import asyncio
import json

import pytest

from research_agent.learning.bundle_cache import export_bundle
from research_agent.learning.corpus import RecordedEmbeddingClient
from research_agent.semantic import AsyncEmbeddingClient, EmbeddingError, cached_embeddings


class FixtureClient(AsyncEmbeddingClient):
    async def embed(self, texts):
        return [[1.0, float(len(text))] for text in texts]


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    chunk = {"id": "c1", "document_id": "d1", "title": "T", "text": "Actual source", "locator": "page 1"}
    query = {"query_id": "q1", "query": "test question", "split": "train"}
    for name, rows in (
        ("corpus.jsonl", [chunk]),
        ("queries.jsonl", [query]),
        ("qrels.jsonl", [{"query_id": "q1", "chunk_id": "c1", "label": 1}]),
    ):
        (root / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    cache = tmp_path / "cache"
    client = FixtureClient("http://example.invalid/v1", "fixed", "test-secret")
    asyncio.run(cached_embeddings(["test question", "T\nActual source"], client, cache))
    return root, cache, client


def run(prepared, output, **kwargs):
    root, cache, client = prepared
    params = {"endpoint": client.endpoint, "model": client.model, "kind": "test_fixture", **kwargs}
    return export_bundle(root, cache, output, **params)


def test_exports_validated_bundle_without_sensitive_input_or_key(prepared, tmp_path):
    output = tmp_path / "bundle.json"
    before = {p.name: p.read_bytes() for p in prepared[1].iterdir()}
    result = run(prepared, output)
    assert result["vectors"] == 2
    payload = output.read_text(encoding="utf-8")
    assert "test question" not in payload and "Actual source" not in payload and "test-secret" not in payload
    assert {p.name: p.read_bytes() for p in prepared[1].iterdir()} == before
    replay = RecordedEmbeddingClient(output)
    assert len(asyncio.run(replay.embed(["test question", "T\nActual source"]))) == 2
    with pytest.raises(ValueError, match="已存在"):
        run(prepared, output)


def test_missing_vector_is_error_and_never_fetched(prepared, tmp_path):
    next(prepared[1].glob("*.json")).unlink()
    output = tmp_path / "bundle.json"
    with pytest.raises(EmbeddingError, match="未联网"):
        run(prepared, output)
    assert not output.exists()


@pytest.mark.parametrize("mutation", ["identity", "dimension", "model", "endpoint", "kind"])
def test_mismatches_are_rejected_without_output(prepared, tmp_path, mutation):
    root, cache, client = prepared
    output = tmp_path / "bundle.json"
    kwargs = {}
    if mutation in {"identity", "dimension"}:
        file = next(cache.glob("*.json"))
        content = json.loads(file.read_text(encoding="utf-8"))
        if mutation == "identity":
            content["model"] = "wrong"
        else:
            content["embedding"] = [1.0, 2.0, 3.0]
        file.write_text(json.dumps(content), encoding="utf-8")
    elif mutation == "model":
        kwargs["model"] = "wrong"
    elif mutation == "endpoint":
        kwargs["endpoint"] = "http://wrong.invalid/v1/embeddings"
    else:
        kwargs["kind"] = "real"
    with pytest.raises((ValueError, EmbeddingError)):
        run(prepared, output, **kwargs)
    assert not output.exists()
