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
from research_agent.llm import ModelClient, ModelError
from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import _bind_claims, answer_from_sources, prepare_sources


def pdf_with_text(text):
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(300, 300), invariant=1)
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


def upload(client, project, text):
    response = client.post(
        f"/api/projects/{project}/documents/upload",
        files={
            "file": ("paper.pdf", pdf_with_text(text), "application/pdf"),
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

    async def one_round(query, first_results, retrieve_round, model, limit):
        return {
            "results": first_results[:limit],
            "trace": {"status": "completed", "stop_reason": "round_limit", "rounds": [], "aspects": []},
        }

    monkeypatch.setattr("research_agent.multi_round_retrieval.multi_round_search", one_round)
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
