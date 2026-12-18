"""Real API + ModelClient protocol integration using an offline HTTP transport.

These fixtures validate schemas, citations and persistence, not model quality.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "isolated-data",
        frontend_dir=tmp_path / "unused-frontend",
        model_base_url="https://provider.invalid/v1",
        model_name="protocol-fixture",
        model_api_key=SecretStr("integration-only-key"),
        model_json_mode=True,
        model_max_tokens=1000,
        api_token=SecretStr(""),
        embedding_base_url="",
        embedding_model="",
        ranker_path="",
        max_auto_pdfs=0,
    )


def seed(client):
    response = client.post("/api/projects", json={"title": "协议集成测试", "question": "比较检索方法"})
    assert response.status_code == 201, response.text
    pid = response.json()["id"]
    documents = []
    for index, (kind, content) in enumerate(
        [
            ("text", "本文采用稀疏词项匹配检索，并以统一的候选集合评估结果。"),
            ("abstract", "摘要说明本文采用语义向量检索，需要在相同数据划分下比较结果。"),
        ]
    ):
        response = client.post(
            f"/api/projects/{pid}/documents",
            json={"title": f"测试论文 {index}", "content": content, "kind": kind},
        )
        assert response.status_code == 201, response.text
        documents.append(response.json()["id"])
    return pid, documents


def completion(value, tokens=17):
    return httpx.Response(
        200,
        json={
            "id": "offline-completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(value, ensure_ascii=False)},
                }
            ],
            "usage": {"total_tokens": tokens},
        },
    )


def provider(settings, responder):
    """Inject only HTTP transport, keeping the production ModelClient untouched."""
    calls = []

    def handler(request):
        assert request.method == "POST"
        assert str(request.url) == "https://provider.invalid/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer integration-only-key"
        body = json.loads(request.content)
        assert body["model"] == "protocol-fixture"
        assert body["max_tokens"] == 1000
        assert body["stream"] is False
        assert body["response_format"] == {"type": "json_object"}
        assert body["messages"][0]["role"] == "system"
        schema = json.loads(body["messages"][0]["content"].rsplit("\n", 1)[1])
        assert schema["additionalProperties"] is False
        data = json.loads(body["messages"][1]["content"])["data"]
        calls.append({"schema": schema, "data": data, "body": body})
        return responder(schema["title"], data, len(calls))

    return ModelClient(settings, transport=httpx.MockTransport(handler)), calls


def answer_from_abstract(data):
    source = next(row for row in data["sources"] if row["source_kind"] == "abstract")
    assert source["source_scope"] == "仅摘要"
    return {
        "answer": "这份摘要说明比较结果需要使用相同的数据划分。",
        "evidence": [{"chunk_id": source["id"], "quote": source["text"]}],
    }


def test_chat_real_adapter_calls_answer_and_support_schemas_then_persists(settings):
    def respond(title, data, call_number):
        if call_number == 1:
            assert title == "AnswerOutput"
            assert data["history"] == []
            return completion(answer_from_abstract(data))
        assert call_number == 2 and title == "AnswerReviewOutput"
        assert data["answer"] == "这份摘要说明比较结果需要使用相同的数据划分。"
        assert data["sources"][0]["source_kind"] == "abstract"
        assert data["sources"][0]["source_scope"] == "仅摘要"
        assert data["citations"][0]["document_id"] == data["sources"][0]["document_id"]
        return completion({"status": "supported", "reason": "引用原文明确要求相同的数据划分。"})

    model, calls = provider(settings, respond)
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid, _ = seed(client)
        response = client.post(f"/api/projects/{pid}/chat", json={"message": "检索方法比较需要什么条件？"})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["verification"]["status"] == "supported"
        assert result["answer"].startswith("资料范围提示：部分引用来自论文摘要")
        citation = result["citations"][0]
        original = app.state.store.get(pid, "chunk", citation["chunk_id"])
        assert citation["quote"] in original["text"]
        assert citation["document_id"] == original["document_id"]
        assert citation["locator"] == original["locator"]
        messages = client.get(f"/api/projects/{pid}/workspace").json()["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[-1]["content"] == result["answer"]
        assert messages[-1]["verification"] == result["verification"]
        assert messages[-1]["citations"] == result["citations"]
    with TestClient(create_app(settings, model)) as client:
        assert client.get(f"/api/projects/{pid}/workspace").json()["messages"] == messages
    assert [call["schema"]["title"] for call in calls] == ["AnswerOutput", "AnswerReviewOutput"]


def comparison_output(data):
    cells = []
    for document in data["documents"]:
        source = document["sources"][0]
        for field in data["fields"]:
            cells.append(
                {
                    "document_id": document["id"],
                    "field": field["id"],
                    "status": "reported",
                    "value": source["text"],
                    "conditions": "仅依据本次提供文本，指标与协议是否一致仍需人工确认。",
                    "evidence": [{"chunk_id": source["id"], "quote": source["text"]}],
                }
            )
    return {
        "cells": cells,
        "differences": [
            {
                "field": "method",
                "summary": "两份资料分别描述词项匹配与语义向量检索。",
                "conditions": "比较条件并未完整给出，不能据此排名优劣。",
                "evidence": [cell["evidence"][0] for cell in cells if cell["field"] == "method"],
            }
        ],
    }


def test_compare_real_adapter_repairs_json_schema_binds_quotes_and_reloads_history(settings):
    def respond(title, data, call_number):
        assert title == "ComparisonOutput"
        assert data["documents"][1]["source_scope"] == "仅摘要"
        if call_number == 1:
            # Valid provider envelope but invalid model JSON schema triggers one repair call.
            return completion({"cells": [], "differences": []}, tokens=5)
        assert call_number == 2
        return completion(comparison_output(data), tokens=19)

    model, calls = provider(settings, respond)
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid, documents = seed(client)
        response = client.post(
            f"/api/projects/{pid}/compare",
            json={
                "document_ids": documents,
                "fields": ["method", "experimental_setup"],
                "question": "比较两篇论文的检索方法与评测条件",
            },
        )
        assert response.status_code == 201, response.text
        result = response.json()
        assert result["usage"] == {"model_calls": 2, "tokens_used": 24}
        assert result["verification"] == "model_assisted"
        assert len(result["cells"]) == 4
        for cell in result["cells"]:
            assert cell["status"] == "reported"
            citation = cell["citations"][0]
            original = app.state.store.get(pid, "chunk", citation["chunk_id"])
            assert original["document_id"] == citation["document_id"] == cell["document_id"]
            assert citation["quote"] in original["text"]
            assert citation["locator"] == original["locator"]
        difference = result["differences"][0]
        assert difference["status"] == "model_assessed"
        assert {citation["document_id"] for citation in difference["citations"]} == set(documents)
        assert client.get(f"/api/projects/{pid}/comparisons").json() == [result]
        assert client.get(f"/api/projects/{pid}/workspace").json()["comparisons"] == [result]
    with TestClient(create_app(settings, model)) as client:
        assert client.get(f"/api/projects/{pid}/comparisons/{result['id']}").json() == result
    assert len(calls) == 2
    assert len(calls[0]["body"]["messages"]) == 2
    assert len(calls[1]["body"]["messages"]) == 3
    assert "未通过结构校验" in calls[1]["body"]["messages"][-1]["content"]


@pytest.mark.parametrize("failure", ["invalid_review_schema", "provider_401"])
def test_chat_review_failure_never_persists_an_unreviewed_answer(settings, failure):
    def respond(title, data, call_number):
        if call_number == 1:
            assert title == "AnswerOutput"
            return completion(answer_from_abstract(data))
        assert title == "AnswerReviewOutput"
        if failure == "provider_401":
            return httpx.Response(401, text="upstream echoed integration-only-key and private body")
        return completion({"status": "definitely_true", "reason": "invalid enum must be rejected"})

    model, calls = provider(settings, respond)
    with TestClient(create_app(settings, model)) as client:
        pid, _ = seed(client)
        response = client.post(f"/api/projects/{pid}/chat", json={"message": "检索方法比较需要什么条件？"})
        assert response.status_code == 503, response.text
        assert "integration-only-key" not in response.text
        assert "private body" not in response.text
        assert client.get(f"/api/projects/{pid}/workspace").json()["messages"] == []
    with TestClient(create_app(settings, model)) as client:
        assert client.get(f"/api/projects/{pid}/workspace").json()["messages"] == []
    assert len(calls) == (2 if failure == "provider_401" else 3)


def test_compare_continuously_invalid_model_json_is_not_saved(settings):
    def respond(title, data, call_number):
        assert title == "ComparisonOutput"
        output = comparison_output(data)
        output["unrequested_command"] = "must not be accepted"
        return completion(output)

    model, calls = provider(settings, respond)
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client)
        response = client.post(
            f"/api/projects/{pid}/compare", json={"document_ids": documents, "fields": ["method"]}
        )
        assert response.status_code == 503, response.text
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []
        assert client.get(f"/api/projects/{pid}/workspace").json()["comparisons"] == []
    with TestClient(create_app(settings, model)) as client:
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []
    assert len(calls) == 2


def test_chat_uses_only_that_conversations_history_including_legacy_records(settings):
    def respond(title, data, call_number):
        if title == "AnswerOutput":
            return completion(answer_from_abstract(data))
        return completion({"status": "supported", "reason": "引用支持回答。"})

    model, calls = provider(settings, respond)
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid, _ = seed(client)
        base = f"/api/projects/{pid}"
        app.state.store.put(pid, "message", {"role": "user", "content": "旧问题", "citations": []})
        a, b = [client.post(f"{base}/conversations").json()["id"] for _ in range(2)]
        for cid, label in [(a, "甲"), (b, "乙"), (a, "追问"), (None, "旧版")]:
            result = client.post(
                f"{base}/chat", json={"message": label + "检索方法比较需要什么条件？", "conversation_id": cid}
            )
            assert result.status_code == 200
        histories = [c["data"]["history"] for c in calls if c["schema"]["title"] == "AnswerOutput"]
        assert histories[:2] == [[], []]
        assert len(histories[2]) == 2 and histories[2][0]["content"].startswith("甲")
        assert histories[3] == [dict(role="user", content="旧问题")]
        messages = client.get(f"{base}/workspace").json()["messages"]
        assert [m.get("conversation_id") for m in messages] == [None, a, a, b, b, a, a, None, None]
