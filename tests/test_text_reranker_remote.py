import copy
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.neural_ranker import NeuralRankerError, rerank_remote
from research_agent.reranker_service import make_server
from research_agent.text_reranker_service import TextCrossEncoder

TOKEN = "test-only-remote-text-token"


class TextFixture:
    identity = "test-domain-cross-encoder"
    model = None

    def __init__(self):
        self.calls = []

    def predict(self, query, documents):
        self.calls.append((query, documents))
        return [float(item["text"].endswith("preferred")) for item in documents]


@pytest.fixture
def remote_text():
    model = TextFixture()
    server = make_server(
        model, TOKEN, 0, max_documents=100, max_text_chars=22001, max_body_bytes=5_000_000, allow_image=False
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", model
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def candidates():
    return [
        {"id": "a", "document_id": "d", "title": "Title A", "text": "other", "locator": "p1", "score": 0.1},
        {
            "id": "b",
            "document_id": "d",
            "title": "Title B",
            "text": "preferred",
            "locator": "p2",
            "score": 0.2,
        },
    ]


def test_remote_text_preserves_inputs_and_returns_full_ranked_set(remote_text):
    url, model = remote_text
    source = candidates()
    before = copy.deepcopy(source)
    result = rerank_remote("question", source, url, TOKEN, limit=2)
    assert [item["id"] for item in result] == ["b", "a"]
    assert source == before
    assert result[0]["neural_score"] == 1
    assert result[0]["neural_model"] == "test-domain-cross-encoder（远程服务）"
    assert result[0]["retrieval_method"] == "cross_encoder"
    assert model.calls == [
        ({"text": "question"}, [{"text": "Title A\nother"}, {"text": "Title B\npreferred"}])
    ]


def test_text_service_auth_limits_and_no_image(remote_text):
    url, model = remote_text
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with pytest.raises(NeuralRankerError):
        rerank_remote("q", candidates(), url, "wrong-token")
    with pytest.raises(NeuralRankerError):
        rerank_remote("q", candidates(), "http://example.org", TOKEN)
    assert (
        httpx.post(
            url + "/score",
            headers=headers,
            json={"query": {"text": "q"}, "documents": [{"text": "x", "image_base64": "AA=="}]},
            trust_env=False,
        ).status_code
        == 400
    )
    assert (
        httpx.post(
            url + "/score",
            headers=headers,
            json={"query": {"text": "q"}, "documents": [{"text": "x"}] * 101},
            trust_env=False,
        ).status_code
        == 400
    )
    assert not model.calls


def test_remote_text_keeps_long_documents_and_accepts_a_full_candidate_window(remote_text):
    url, model = remote_text
    source = [
        {"id": f"{index:03}", "document_id": "d", "title": "Title", "text": "文" * 6000, "locator": "p1"}
        for index in range(80)
    ]
    result = rerank_remote("问题", source, url, TOKEN, limit=80)
    assert len(result) == 80
    assert len(model.calls[0][1]) == 80
    assert model.calls[0][1][0]["text"] == "Title\n" + "文" * 6000


def test_nonfinite_remote_scores_fail_atomically(remote_text):
    url, model = remote_text
    source = candidates()
    before = copy.deepcopy(source)
    model.predict = lambda _query, _documents: [1.0, float("nan")]
    with pytest.raises(NeuralRankerError):
        rerank_remote("question", source, url, TOKEN, limit=2)
    assert source == before


def test_text_model_uses_exact_query_and_document_input(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 512}), encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    calls = []

    class Model:
        def predict(self, pairs, **kwargs):
            calls.append((pairs, kwargs))
            return [0.75]

    handle = SimpleNamespace(model=Model(), lock=threading.Lock())
    monkeypatch.setattr("research_agent.text_reranker_service._load_model", lambda *_: handle)
    service = TextCrossEncoder(str(tmp_path), "cpu", "fixture")
    assert service.predict({"text": "question"}, [{"text": "title\nsource"}]) == [0.75]
    assert calls[0][0] == [("question", "title\nsource")]
    assert calls[0][1]["activation_fn"](-2.5) == -2.5
    assert service.model is handle.model


def test_settings_report_the_two_rerankers_without_exposing_tokens(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        cross_encoder_url="http://127.0.0.1:18895",
        cross_encoder_token=SecretStr(TOKEN),
        multimodal_reranker_url="http://127.0.0.1:18894",
        multimodal_reranker_token=SecretStr(TOKEN),
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/settings")
    assert response.status_code == 200
    body = response.json()
    assert body["cross_encoder_configured"] and body["cross_encoder_remote"]
    assert body["multimodal_reranker_configured"] and body["multimodal_reranker_remote"]
    assert TOKEN not in response.text


@pytest.mark.parametrize("url", ["http://example.org", "https://127.0.0.1", "http://localhost/path"])
def test_text_service_url_requires_a_loopback_tunnel(url):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, cross_encoder_url=url)
