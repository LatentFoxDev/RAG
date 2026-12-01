import base64
import socket
import threading

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from research_agent.config import Settings
from research_agent.multimodal_reranker import MultimodalRerankerError, RemoteQwenVLReranker
from research_agent.reranker_service import MAX_BODY_BYTES, make_server

TOKEN = "fixture-only-test-token"


class FakeReranker:
    identity = "fake-model"

    def __init__(self):
        self.calls = []

    def predict(self, query, documents):
        self.calls.append((query, documents))
        return [document["image"].getpixel((0, 0))[2] / 255 for document in documents]


@pytest.fixture
def service():
    model = FakeReranker()
    server = make_server(model, TOKEN, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", model
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_remote_scoring_preserves_text_images_and_order(service):
    url, model = service
    client = RemoteQwenVLReranker(url, TOKEN)
    query = {"text": "research question", "image": Image.new("RGB", (4, 4), "red")}
    documents = [
        {"text": "blue page", "image": Image.new("RGB", (4, 4), "blue")},
        {"text": "red page", "image": Image.new("RGB", (4, 4), "red")},
    ]
    assert client.predict(query, documents) == [1.0, 0.0]
    assert client.identity == "fake-model（远程服务）"
    received_query, received_docs = model.calls[0]
    assert received_query["text"] == "research question"
    assert received_query["image"].getpixel((0, 0)) == (255, 0, 0)
    assert [item["text"] for item in received_docs] == ["blue page", "red page"]


def test_service_requires_token_and_rejects_malformed_inputs(service):
    url, model = service
    headers = {"Authorization": f"Bearer {TOKEN}"}
    assert httpx.get(url + "/health", trust_env=False).status_code == 401
    assert httpx.get(url + "/health", headers=headers, trust_env=False).status_code == 200
    for payload in (
        {"query": {"text": "q"}, "documents": []},
        {"query": {"text": "q"}, "documents": [{"image_base64": "not base64"}]},
        {"query": {"text": "q"}, "documents": [{"text": "x" * 5001}]},
        {"query": {"text": "q"}, "documents": [{"text": "a"}] * 5},
        {"query": {"text": "q"}, "documents": [{"image_base64": base64.b64encode(b"bad").decode()}]},
    ):
        assert httpx.post(url + "/score", json=payload, headers=headers, trust_env=False).status_code == 400
    assert not model.calls
    with pytest.raises(MultimodalRerankerError):
        RemoteQwenVLReranker(url, "wrong-fixture-token").predict({"text": "q"}, [{"text": "d"}])


def test_service_rejects_oversized_body_before_reading(service):
    url, model = service
    port = int(url.rsplit(":", 1)[1])
    with socket.create_connection(("127.0.0.1", port), timeout=3) as conn:
        conn.sendall(
            f"POST /score HTTP/1.0\r\nAuthorization: Bearer {TOKEN}\r\n"
            f"Content-Length: {MAX_BODY_BYTES + 1}\r\nContent-Type: application/json\r\n\r\n".encode()
        )
        assert b" 400 " in conn.recv(1024)
    assert not model.calls


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org:8894",
        "https://127.0.0.1",
        "http://user@localhost",
        "http://127.0.0.1/path",
        "http://localhost?token=x",
    ],
)
def test_remote_url_only_accepts_loopback_tunnels(url):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, multimodal_reranker_url=url)


def test_encoded_images_must_be_bounded(monkeypatch):
    image = Image.new("RGB", (2, 2), "red")
    monkeypatch.setattr(image, "save", lambda buffer, **_: buffer.write(b"x" * (12 * 1024 * 1024 + 1)))
    with pytest.raises(MultimodalRerankerError, match="图片过大"):
        RemoteQwenVLReranker._encode({"image": image})
