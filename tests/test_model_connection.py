"""Explicit connection checking must exercise the real adapter without sending research data."""

import json

import httpx
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient


def configured(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        model_base_url="https://provider.invalid/v1",
        model_name="model-fixture",
        model_api_key=SecretStr("private-key-fixture"),
        api_token=SecretStr("workspace-token"),
        embedding_base_url="",
        embedding_model="",
        ranker_path="",
    )


def test_model_check_uses_opt_in_fixed_prompt_reports_usage_and_requires_access_token(tmp_path):
    settings = configured(tmp_path)
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        assert json.loads(body["messages"][1]["content"])["data"] == {}
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"status":"ok"}'}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 12},
            },
        )

    with TestClient(
        create_app(settings, ModelClient(settings, transport=httpx.MockTransport(provider)))
    ) as client:
        assert client.get("/api/settings").status_code == 200
        assert requests == []  # Configuration display cannot accidentally incur fees.
        assert client.post("/api/settings/model-check").status_code == 401
        assert requests == []
        result = client.post("/api/settings/model-check", headers={"Authorization": "Bearer workspace-token"})
        assert result.status_code == 200
        assert result.json()["status"] == "ok"
        assert result.json()["model_calls"] == 1
        assert result.json()["reported_tokens"] == 12
        assert "private-key-fixture" not in result.text
        assert "workspace-token" not in result.text
    assert len(requests) == 1


def test_model_check_failure_does_not_expose_upstream_body_or_retry_unauthorized(tmp_path):
    settings = configured(tmp_path)
    calls = []

    def provider(request):
        calls.append(request)
        return httpx.Response(401, text="upstream echoed private-key-fixture")

    with TestClient(
        create_app(settings, ModelClient(settings, transport=httpx.MockTransport(provider)))
    ) as client:
        result = client.post("/api/settings/model-check", headers={"Authorization": "Bearer workspace-token"})
    assert result.status_code == 503
    assert "HTTP 401" in result.text
    assert "private-key-fixture" not in result.text
    assert len(calls) == 1


def test_model_check_missing_configuration_never_calls_provider(tmp_path):
    settings = configured(tmp_path)
    settings.model_name = ""
    requests = []

    def provider(request):
        requests.append(request)
        return httpx.Response(500)

    with TestClient(
        create_app(settings, ModelClient(settings, transport=httpx.MockTransport(provider)))
    ) as client:
        result = client.post("/api/settings/model-check", headers={"Authorization": "Bearer workspace-token"})
    assert result.status_code == 503
    assert "尚未配置" in result.text
    assert requests == []


def test_local_connection_check_never_falls_back_to_main_provider(tmp_path):
    settings = configured(tmp_path)
    requests = []

    def provider(request):
        requests.append(request)
        body = json.loads(request.content)
        assert str(request.url) == "http://127.0.0.1:8894/v1/chat/completions"
        assert "authorization" not in request.headers
        assert body["model"] == "Qwen3.5-2B"
        assert json.loads(body["messages"][1]["content"])["data"] == {}
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"status":"ok"}'}, "finish_reason": "stop"}]}
        )

    headers = {"Authorization": "Bearer workspace-token"}
    path = "/api/settings/model-check?target=local"
    transport = httpx.MockTransport(provider)
    with TestClient(create_app(settings, ModelClient(settings, transport))) as client:
        assert client.post(path, headers=headers).status_code == 503
        assert client.post("/api/settings/model-check?target=invalid", headers=headers).status_code == 422
        assert not requests
    settings.local_answer_base_url = "http://127.0.0.1:8894/v1"
    settings.local_answer_model_name = "Qwen3.5-2B"
    with TestClient(create_app(settings, ModelClient(settings, transport))) as client:
        assert client.post(path).status_code == 401
        assert client.post(path, headers=headers).json()["status"] == "ok"
    assert len(requests) == 1


def test_settings_discloses_local_embedding_truncation(tmp_path):
    from research_agent.local_embeddings import MODEL_ID

    settings = configured(tmp_path)
    settings.embedding_base_url = "http://127.0.0.1:8910/v1"
    settings.embedding_model = MODEL_ID
    with TestClient(create_app(settings)) as client:
        body = client.get("/api/settings").json()
    assert body["embedding_model"] == MODEL_ID
    assert "128" in body["embedding_note"]
    assert "后续部分不会进入向量" in body["embedding_note"]


def test_settings_distinguishes_windowed_model_without_claiming_improvement(tmp_path):
    from research_agent.long_text_embeddings import LONG_MODEL_ID

    settings = configured(tmp_path)
    settings.embedding_base_url = "http://127.0.0.1:8910/v1"
    settings.embedding_model = LONG_MODEL_ID
    with TestClient(create_app(settings)) as client:
        body = client.get("/api/settings").json()
    assert body["embedding_model"] == LONG_MODEL_ID
    assert "分窗口" in body["embedding_note"]
    assert "仍需单独评测" in body["embedding_note"]
