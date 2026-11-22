import asyncio
import threading

import httpx
import pytest

from research_agent.local_embeddings import MODEL_ID, create_server, load_model
from research_agent.semantic import AsyncEmbeddingClient


@pytest.fixture
def local_server():
    class FakeEncoder:
        def encode(self, texts, normalize_embeddings, show_progress_bar):
            assert normalize_embeddings and not show_progress_bar
            return [[float(len(t)), 1.0] for t in texts]

    server = create_server(0, FakeEncoder())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_existing_embedding_client_works_with_loopback_service(local_server):
    client = AsyncEmbeddingClient(local_server + "/v1", MODEL_ID)
    vectors = asyncio.run(client.embed(["第一份内容", "second document"]))
    assert len(vectors) == 2
    assert all(len(v) == 2 for v in vectors)
    assert vectors[0] != vectors[1]
    health = httpx.get(local_server + "/health").json()
    assert health["device"] == "cpu"
    assert health["max_sequence_tokens"] == 128
    assert "truncated" in health["truncation"]


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "other", "input": ["text"]},
        {"model": MODEL_ID, "input": []},
        {"model": MODEL_ID, "input": [""]},
        {"model": MODEL_ID, "input": ["a"] * 65},
        {"model": MODEL_ID, "input": ["text"], "encoding_format": "base64"},
        {"model": MODEL_ID, "input": ["text"], "unexpected": True},
    ],
)
def test_input_errors_fail_closed(local_server, payload):
    assert httpx.post(local_server + "/v1/embeddings", json=payload).status_code == 400


def test_requires_pinned_existing_weights_without_downloading(tmp_path):
    with pytest.raises(ValueError, match="不会自动下载"):
        load_model(tmp_path, 1)
    (tmp_path / "model.safetensors").write_bytes(b"not the pinned weights")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(tmp_path, 1)
