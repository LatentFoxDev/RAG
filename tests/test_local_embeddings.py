import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from research_agent.cli import local_embeddings
from research_agent.config import Settings
from research_agent.local_embeddings import LONG_MODEL_ID, MODEL_ID, create_server, load_model
from research_agent.semantic import AsyncEmbeddingClient


def test_shared_embedding_service_is_scoped_to_launch(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path, embedding_api_key="test-only")
    with local_embeddings(settings, None, 0) as unchanged:
        assert unchanged is settings
    monkeypatch.setattr("research_agent.local_embeddings.load_model", lambda directory, threads: object())
    with local_embeddings(settings, tmp_path, 0) as active:
        assert active.embedding_model == LONG_MODEL_ID
        assert not active.embedding_api_key.get_secret_value()
        host = active.embedding_base_url.removesuffix("/v1")
        assert host.startswith("http://127.0.0.1:")
        assert httpx.get(host + "/health", trust_env=False).is_success
    assert settings.embedding_api_key.get_secret_value()
    with pytest.raises(httpx.TransportError):
        httpx.get(host + "/health", trust_env=False, timeout=0.5)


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


@pytest.fixture
def embedding_proxy(monkeypatch):
    received = []

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            body = b'{"data":[{"index":0,"embedding":[1.0,0.0]}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler) as server:
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("NO_PROXY", "")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield received
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("hostname", ["127.0.0.1", "localhost"])
def test_existing_embedding_client_works_with_loopback_service(local_server, embedding_proxy, hostname):
    base_url = local_server.replace("127.0.0.1", hostname)
    client = AsyncEmbeddingClient(base_url + "/v1", MODEL_ID)
    vectors = asyncio.run(client.embed(["第一份内容", "second document"]))
    assert len(vectors) == 2
    assert all(len(v) == 2 for v in vectors)
    assert vectors[0] != vectors[1]
    assert embedding_proxy == []
    health = httpx.get(local_server + "/health", trust_env=False).json()
    assert health["device"] == "cpu"
    assert health["max_sequence_tokens"] == 128
    assert "truncated" in health["truncation"]


def test_remote_embedding_client_can_use_configured_proxy(embedding_proxy):
    client = AsyncEmbeddingClient("http://embed.example.invalid/v1", MODEL_ID)
    assert asyncio.run(client.embed(["向量服务测试"])) == [[1.0, 0.0]]
    assert embedding_proxy == ["http://embed.example.invalid/v1/embeddings"]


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
    assert httpx.post(local_server + "/v1/embeddings", json=payload, trust_env=False).status_code == 400


def test_requires_pinned_existing_weights_without_downloading(tmp_path):
    with pytest.raises(ValueError, match="不会自动下载"):
        load_model(tmp_path, 1)
    (tmp_path / "model.safetensors").write_bytes(b"not the pinned weights")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(tmp_path, 1)
