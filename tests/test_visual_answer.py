import asyncio
import base64
import json
from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from reportlab.pdfgen.canvas import Canvas

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient, ModelError, ModelTransportError, structured_prompt
from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import (
    _bind_claims,
    answer_from_sources,
    prepare_sources,
)


def test_qwen2b_text_prompt_requires_quotes_and_preserves_image_rules_for_mixed_sources():
    payload = {
        "question": "实验结果？",
        "sources": [{"kind": "chunk", "source_id": "T1", "text": "测试资料"}],
    }
    task = "图片引用可留空。"
    _, text = structured_prompt(task, payload, VisualAnswerOutput, profile="qwen2b")
    assert "至少 8 个连续字符" in json.loads(text)["task"]
    assert task not in text
    payload["sources"].append({"kind": "page_image", "source_id": "P1"})
    _, mixed = structured_prompt(task, payload, VisualAnswerOutput, profile="qwen2b")
    assert task in json.loads(mixed)["task"]


def pdf_with_text(text, *, page_count=1):
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(300, 300), invariant=1)
    for _ in range(page_count):
        canvas.drawString(20, 250, text)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def completion(data):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}],
            "usage": {"total_tokens": 20},
        },
    )


def make_project(client):
    return client.post("/api/projects", json={"title": "视觉证据测试", "question": "实验结果"}).json()["id"]


def upload(client, project, text, *, page_count=1):
    response = client.post(
        f"/api/projects/{project}/documents/upload",
        files={
            "file": ("paper.pdf", pdf_with_text(text, page_count=page_count), "application/pdf"),
        },
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_chat_sends_actual_retrieved_pdf_images_and_persists_page_references(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_name="deepseek-flash",
        model_api_key=SecretStr("test-key"),
        model_base_url="https://api.deepseek.com/v1",
    )
    calls = []

    def handler(request):
        body = json.loads(request.content)
        user = body["messages"][1]["content"]
        assert isinstance(user, list)
        images = [part["image_url"]["url"] for part in user if part["type"] == "image_url"]
        assert len(images) == 1
        assert base64.b64decode(images[0].split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
        task_data = json.loads(user[0]["text"])["data"]
        assert task_data["sources"][0]["kind"] == "page_image"
        calls.append(body)
        if len(calls) == 1:
            return completion(
                {
                    "status": "answerable",
                    "claims": [{"text": "Result is 42.", "references": [{"source_id": "P1", "quote": ""}]}],
                }
            )
        return completion(
            {
                "verdicts": [
                    {"claim_index": 0, "status": "supported", "reason": "The page supports the result."}
                ]
            }
        )

    model = ModelClient(settings, transport=httpx.MockTransport(handler))
    app = create_app(settings, model)
    with TestClient(app) as client:
        assert client.get("/api/settings").json()["visual_answer_configured"] is True
        pid = make_project(client)
        doc = upload(client, pid, "Result is 42 in the experiment.")
        response = client.post(f"/api/projects/{pid}/chat", json={"message": "Result experiment"})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["answer"] == "Result is 42. [P1]"
        assert data["answer_trace"]["image_count"] == 1
        assert data["visual_references"][0]["document_id"] == doc
        assert data["visual_references"][0]["page_number"] == 1
        assert len(data["visual_references"][0]["image_sha256"]) == 64
        ref = data["visual_references"][0]
        image_endpoint = f"/api/projects/{pid}/documents/{doc}/pages/1/image"
        assert (
            client.get(
                image_endpoint, params={"pdf_sha256": ref["pdf_sha256"], "image_sha256": ref["image_sha256"]}
            ).status_code
            == 200
        )
        assert client.get(image_endpoint, params={"pdf_sha256": "0" * 64}).status_code == 409
        assert client.get(image_endpoint, params={"image_sha256": "0" * 64}).status_code == 409
        assert client.get(image_endpoint, params={"pdf_sha256": "无效"}).status_code == 422
        assert data["citations"] == []  # A page reference is not a verified text quotation.
        assert data["verification"]["status"] == "supported"
        stored = client.get(f"/api/projects/{pid}/workspace").json()["messages"][-1]
        assert stored["visual_references"] == data["visual_references"]
        assert "data:image" not in json.dumps(stored)
    assert len(calls) == 2  # Both generation and review received the actual image.


def test_project_scope_and_invalid_or_unseen_references_are_rejected(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path))
    with TestClient(app) as client:
        first, other = make_project(client), make_project(client)
        own = upload(client, first, "Own visible evidence")
        foreign = upload(client, other, "Another project's evidence")
        sources, images = prepare_sources(
            app.state.store,
            first,
            [
                {"kind": "page", "id": f"{foreign}:p1"},
                {"kind": "page", "id": f"{own}:p1"},
            ],
        )
        assert len(sources) == len(images) == 1
        assert sources[0]["document_id"] == own
        output = VisualAnswerOutput.model_validate(
            {
                "status": "answerable",
                "claims": [
                    {"text": "made-up source", "references": [{"source_id": "P2", "quote": ""}]},
                    {"text": "actual source", "references": [{"source_id": "P1", "quote": ""}]},
                ],
            }
        )
        claims, _, refs, rejected = _bind_claims(output, sources, images)
        assert [claim["text"] for claim in claims] == ["actual source"]
        assert len(refs) == rejected == 1
        assert not _bind_claims(output, sources, [])[0]  # Image wasn't actually supplied.


def test_page_text_citations_match_one_supplied_excerpt():
    source = {
        "source_id": "P1",
        "kind": "page_text",
        "document_id": "paper",
        "page_number": 1,
        "locator": "第 1 页",
        "text": "Page introduction.",
        "text_evidence": [{"quote": "Figure caption"}, {"quote": "Method details"}],
    }
    output = VisualAnswerOutput.model_validate(
        {
            "status": "answerable",
            "claims": [
                {"text": "valid", "references": [{"source_id": "P1", "quote": "Method details"}]},
                {"text": "invalid", "references": [{"source_id": "P1", "quote": "caption Method"}]},
            ],
        }
    )
    claims, citations, _, rejected = _bind_claims(output, [source], [])
    assert [claim["text"] for claim in claims] == ["valid"]
    assert citations[0]["quote"] == "Method details"
    assert rejected == 1


def test_text_references_require_real_verbatim_source():
    sources = [
        {
            "source_id": "T1",
            "kind": "chunk",
            "chunk_id": "c1",
            "document_id": "d1",
            "locator": "section",
            "text": "This is the exact source text.",
        }
    ]
    output = VisualAnswerOutput.model_validate(
        {
            "status": "answerable",
            "claims": [
                {"text": "bad", "references": [{"source_id": "T1", "quote": "A fabricated quotation"}]},
                {"text": "good", "references": [{"source_id": "T1", "quote": "exact source text"}]},
            ],
        }
    )
    claims, citations, refs, rejected = _bind_claims(output, sources, [])
    assert [claim["text"] for claim in claims] == ["good"]
    assert citations[0]["quote"] == "exact source text"
    assert not refs and rejected == 1


def test_review_keeps_only_supported_claims_and_rejects_incomplete_review():
    source = {
        "source_id": "T1",
        "kind": "chunk",
        "chunk_id": "c1",
        "document_id": "d1",
        "locator": "section",
        "text": "This is the exact source text.",
    }

    class StubModel:
        def __init__(self, verdicts):
            self.verdicts = verdicts

        async def structured(self, task, payload, schema, **kwargs):
            if schema is VisualAnswerOutput:
                return schema.model_validate(
                    {
                        "status": "answerable",
                        "claims": [
                            {
                                "text": "Supported fact",
                                "references": [{"source_id": "T1", "quote": "exact source text"}],
                            },
                            {
                                "text": "Unsupported claim",
                                "references": [{"source_id": "T1", "quote": "exact source text"}],
                            },
                        ],
                    }
                )
            return schema.model_validate({"verdicts": self.verdicts})

    verdicts = [
        {"claim_index": 0, "status": "supported", "reason": "Supported."},
        {"claim_index": 1, "status": "partial", "reason": "Conditions unclear."},
    ]
    result = asyncio.run(answer_from_sources(StubModel(verdicts), "question", [source], [], []))
    assert "Supported fact" in result["answer"]
    assert "Unsupported claim" not in result["answer"]
    assert result["verification"]["status"] == "partial"
    assert result["answer_trace"]["omitted_claims"] == 1
    with pytest.raises(ModelError, match="不完整或编号重复"):
        asyncio.run(answer_from_sources(StubModel(verdicts[:1]), "question", [source], [], []))
    with pytest.raises(ModelError, match="不完整或编号重复"):
        asyncio.run(answer_from_sources(StubModel([verdicts[0], verdicts[0]]), "question", [source], [], []))


@pytest.mark.parametrize(
    "profile, image_position, page_count",
    [
        ("standard", "last", 1),
        ("compact", "first", 8),
        ("qwen2b", "first", 1),
        ("focused", "first", 1),
        ("concise", "first", 1),
    ],
)
def test_local_snapshot_answer_sends_pdf_to_loopback_without_cloud_credentials(
    tmp_path, profile, image_position, page_count
):
    calls = []

    def handler(request):
        assert request.url == "http://127.0.0.1:8894/v1/chat/completions"
        assert "Authorization" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == "local-evidence"
        assert body["response_format"]["type"] == "json_object"
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        parts = body["messages"][1]["content"]
        content = parts[-1] if image_position == "first" else parts[0]
        sent = json.loads(content["text"])
        payload = sent if profile in ("focused", "concise") else sent["data"]
        if profile == "qwen2b" and "answer_claims" in payload:
            assert "答非所问" in sent["task"]
            assert "insufficient" in sent["task"]
        assert payload["question"] == "Result experiment"
        assert ("pdf_sha256" in payload["sources"][0]) == (profile == "standard")
        images = [part["image_url"]["url"] for part in parts if part["type"] == "image_url"]
        expected_count = 1 if "answer_claims" in payload else page_count
        assert len(payload["sources"]) == len(images) == expected_count
        assert all(
            base64.b64decode(image.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n") for image in images
        )
        calls.append(payload)
        if "answer_claims" in payload:
            return completion(
                {"verdicts": [{"claim_index": 0, "status": "supported", "reason": "原页给出结果。"}]}
            )
        assert payload.get("history", []) == []
        return completion(
            {
                "status": "answerable",
                "claims": [{"text": "Result is 42.", "references": [{"source_id": "P1", "quote": ""}]}],
            }
        )

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_name="",
        model_api_key=SecretStr("fixture-credential"),
        local_answer_base_url="http://127.0.0.1:8894/v1",
        local_answer_model_name="local-evidence",
        local_answer_profile=profile,
        local_answer_image_position=image_position,
    )
    model = ModelClient(settings, transport=httpx.MockTransport(handler))
    with TestClient(create_app(settings, model)) as client:
        advertised = client.get("/api/settings").json()
        assert advertised["model_configured"] is False
        assert advertised["answer_model_configured"] is True
        assert advertised["local_answer_model_name"] == "local-evidence"
        pid = make_project(client)
        doc = upload(client, pid, "Result is 42 in the experiment.", page_count=page_count)
        retrieved = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "Result experiment"})
        assert retrieved.status_code == 200, retrieved.text
        snapshot = retrieved.json()["snapshot_id"]
        response = client.post(f"/api/projects/{pid}/answer-from-retrieval", json={"snapshot_id": snapshot})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["answer_trace"]["model"] == "local-evidence"
        assert result["answer_trace"]["retrieval_reused"] is True
        assert result["answer"] == "Result is 42. [P1]"
        assert result["visual_references"][0]["document_id"] == doc
        assert result["used_sources"][0]["pdf_sha256"] == result["visual_references"][0]["pdf_sha256"]
        assert calls[0]["sources"][:1] == calls[1]["sources"]
        assert len(calls) == 2


@pytest.mark.parametrize(
    "endpoint",
    ["https://model.example/v1", "http://192.168.8.15:8080/v1", "http://127.0.0.1:8080/v1?token=fixture"],
)
def test_local_answer_settings_restrict_destination_to_loopback(endpoint):
    with pytest.raises(ValueError, match="地址"):
        Settings(_env_file=None, local_answer_base_url=endpoint, local_answer_model_name="local-evidence")


@pytest.mark.parametrize("status", [None, 503])
def test_local_answer_reports_infrastructure_failure_after_retry(status):
    calls = []

    def handler(request):
        calls.append(request.url)
        if status is None:
            raise httpx.ConnectError("fixture service failure", request=request)
        return httpx.Response(status)

    settings = Settings(
        _env_file=None,
        model_name="local-evidence",
        model_base_url="http://127.0.0.1:8894/v1",
        model_allow_no_key=True,
    )
    model = ModelClient(settings, transport=httpx.MockTransport(handler), local_answer=True)
    with pytest.raises(ModelTransportError):
        asyncio.run(
            model.structured("根据证据回答", {"question": "结果是什么？", "sources": []}, VisualAnswerOutput)
        )
    assert len(calls) == 2


@pytest.mark.parametrize("entry", ["answer-from-retrieval", "chat"])
def test_named_figure_with_second_question_sends_both_retrieved_sources(tmp_path, entry):
    question = "What is the validation accuracy in Figure 3, and where did the training dataset come from?"
    caption = "Figure 3: Validation accuracy was 84 percent."
    training_source = "The training dataset came from the North Lab archive."
    claims = [
        {"text": "Validation accuracy was 84 percent.", "references": [{"source_id": "P1", "quote": ""}]},
        {"text": training_source, "references": [{"source_id": "T1", "quote": training_source}]},
    ]
    calls = []

    def handler(request):
        parts = json.loads(request.content)["messages"][1]["content"]
        payload = json.loads(next(part["text"] for part in parts if part["type"] == "text"))["data"]
        sources = {source["source_id"]: source for source in payload["sources"]}
        assert set(sources) == {"P1", "T1"}
        assert sources["P1"]["kind"] == "page_image"
        assert caption in sources["P1"]["text"] or any(
            caption in passage["quote"] for passage in sources["P1"].get("text_evidence", [])
        )
        assert training_source in sources["T1"]["text"]
        assert sum(part["type"] == "image_url" for part in parts) == 1
        if "answer_claims" in payload:
            calls.append("review")
            verdicts = [
                {"claim_index": i, "status": "supported", "reason": "对应来源支持。"}
                for i in range(len(claims))
            ]
            return completion({"verdicts": verdicts})
        calls.append("generation")
        return completion({"status": "answerable", "claims": claims})

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        local_answer_base_url="http://127.0.0.1:8894/v1",
        local_answer_model_name="local-evidence",
    )
    model = ModelClient(settings, transport=httpx.MockTransport(handler))
    with TestClient(create_app(settings, model)) as client:
        pid = make_project(client)
        root = f"/api/projects/{pid}"
        figure_id = upload(client, pid, caption)
        text = client.post(
            f"{root}/documents/upload", files={"file": ("methods.txt", training_source, "text/plain")}
        )
        assert text.status_code == 201, text.text
        text_id = text.json()["id"]
        if entry == "chat":
            request = {"message": question}
        else:
            retrieval = client.post(f"{root}/retrieve/unified", json={"query": question})
            assert retrieval.status_code == 200, retrieval.text
            assert {hit["document_id"] for hit in retrieval.json()["results"]} == {figure_id, text_id}
            request = {"snapshot_id": retrieval.json()["snapshot_id"]}
        response = client.post(f"{root}/{entry}", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["answer"] == f"Validation accuracy was 84 percent. [P1]\n\n{training_source} [T1]"
        assert result["visual_references"][0]["document_id"] == figure_id
        assert result["citations"][0]["document_id"] == text_id
        assert calls == ["generation", "review"]
