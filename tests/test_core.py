import asyncio
import json
from io import BytesIO

import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.db import NotFoundError, Store
from research_agent.evidence import bind_evidence
from research_agent.exports import export_report
from research_agent.llm import ModelClient, ModelError
from research_agent.schemas import ModelConnectionOutput

TEXT = "检索策略的比较需要采用相同的数据划分与候选数量。这是一份测试用材料。"


class ScriptedModel:
    """Deterministic integration double; no network or model-quality claim."""

    def __init__(self):
        self.calls = []

    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        if before_call:
            before_call()
        self.calls.append(schema.__name__)
        if on_usage:
            on_usage(15)
        if schema.__name__ == "AnswerOutput":
            chunk = payload["sources"][0]
            value = dict(
                answer="应控制数据划分与候选数量。", evidence=[dict(chunk_id=chunk["id"], quote=TEXT[:30])]
            )
        elif schema.__name__ == "AnswerReviewOutput":
            value = dict(status="supported", reason="原文说明了比较条件。")
        else:
            raise AssertionError(schema)
        return schema.model_validate(value)


@pytest.fixture
def configured(tmp_path):
    return Settings(
        _env_file=None, data_dir=tmp_path, model_name="test-model", model_api_key=SecretStr("test-key")
    )


def make_project(client):
    response = client.post("/api/projects", json=dict(title="测试课题", question="如何比较检索策略？"))
    assert response.status_code == 201, response.text
    return response.json()["id"]


def add_source(client, pid):
    response = client.post(f"/api/projects/{pid}/documents", json=dict(title="测试来源", content=TEXT))
    assert response.status_code == 201, response.text
    return response.json()


def test_legacy_task_records_are_preserved_without_runnable_endpoints(configured):
    model = ScriptedModel()
    app = create_app(configured, model)
    store = app.state.store
    project = store.create_project("历史课题", "如何比较检索策略？")
    pid = project["id"]
    run = store.put(pid, "run", {"status": "running"})
    schedule = store.put(pid, "schedule", {"enabled": True, "next_run_at": "2000-01-01"})
    checkpoint = configured.data_dir / "checkpoints.sqlite"
    checkpoint.write_bytes(b"legacy test checkpoint")

    with TestClient(app) as client:
        paths = app.openapi()["paths"]
        assert not any("/runs" in path or "/schedule" in path for path in paths)
        workspace = client.get(f"/api/projects/{pid}/workspace").json()
        assert "runs" not in workspace and "schedules" not in workspace
        backup = client.get(f"/api/projects/{pid}/export").json()
        assert backup["runs"] == [run]
        assert backup["schedules"] == [schedule]
        assert model.calls == []
        assert checkpoint.read_bytes() == b"legacy test checkpoint"


def test_scope_isolation_and_versioned_memory(configured):
    with TestClient(create_app(configured)) as client:
        first, second = make_project(client), make_project(client)
        doc = add_source(client, first)
        invalid = client.post(
            f"/api/projects/{second}/memories",
            json=dict(kind="finding", content="跨课题", source_ids=[doc["id"]]),
        )
        assert invalid.status_code == 404
        memory = client.post(
            f"/api/projects/{first}/memories", json=dict(kind="decision", content="旧决定")
        ).json()
        assert (
            client.patch(
                f"/api/projects/{second}/memories/{memory['id']}", json={"content": "错误覆盖"}
            ).status_code
            == 404
        )
        edited = client.patch(
            f"/api/projects/{first}/memories/{memory['id']}", json={"content": "新决定"}
        ).json()
        assert edited["version"] == 2
        history = client.get(f"/api/projects/{first}/audit").json()["events"]
        assert history[-1]["before"]["content"] == "旧决定"
        assert client.delete(f"/api/projects/{first}/memories/{memory['id']}").status_code == 200
        assert client.get(f"/api/projects/{first}/workspace").json()["memories"][0]["status"] == "superseded"


def test_no_key_is_explicit_no_fake_research(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, model_name="", model_api_key=SecretStr(""))
    with TestClient(create_app(settings)) as client:
        pid = make_project(client)
        assert client.get("/api/settings").json()["model_configured"] is False
        assert client.post(f"/api/projects/{pid}/chat", json=dict(message="问题")).status_code == 503
        demo = client.post("/api/demo").json()["project_id"]
        assert client.post("/api/demo").json()["project_id"] == demo
        assert "示例" in client.get(f"/api/projects/{demo}/workspace").json()["project"]["title"]


def test_auth_origin_and_secret_redaction(configured):
    configured.api_token = SecretStr("access-secret")
    with TestClient(create_app(configured)) as client:
        assert client.get("/api/projects").status_code == 401
        assert (
            client.get("/api/projects", headers={"Authorization": "Bearer access-secret"}).status_code == 200
        )
        assert "test-key" not in client.get("/api/settings").text
        assert (
            client.post(
                "/api/demo",
                headers={"Origin": "https://evil.example", "Authorization": "Bearer access-secret"},
            ).status_code
            == 403
        )


def test_model_adapter_retries_and_schema_validation(configured):
    calls = []

    def response(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "invalid"}}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"status": "ok"})}}],
                "usage": {"total_tokens": 20},
            },
        )

    client = ModelClient(configured, httpx.MockTransport(response))
    result = asyncio.run(client.structured("check", {}, ModelConnectionOutput))
    assert result.status == "ok" and len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_model_adapter_does_not_echo_upstream_secrets(configured):
    client = ModelClient(
        configured, httpx.MockTransport(lambda _: httpx.Response(401, text="secret-test-key"))
    )
    with pytest.raises(ModelError) as exc:
        asyncio.run(client.structured("check", {}, ModelConnectionOutput))
    assert "secret-test-key" not in str(exc.value)


def test_evidence_matching_and_export_escaping():
    chunks = [dict(id="c1", document_id="d1", text="This is an exact original passage.", locator="page 1")]
    evidence, errors = bind_evidence(
        [
            dict(chunk_id="c1", quote="This is an exact original"),
            dict(chunk_id="other", quote="made up source"),
        ],
        chunks,
    )
    assert len(evidence) == 1 and len(errors) == 1
    report = dict(
        title="<script>alert(1)</script>", version=1, body="# 中文报告\n\n<script>alert(1)</script>"
    )
    page, _, _ = export_report(report, "html")
    assert b"<script>" not in page
    content, _, _ = export_report(report, "docx")
    document = Document(BytesIO(content))
    assert "中文报告" in document.paragraphs[0].text


def test_store_rejects_cross_project_id_reuse(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    a, b = store.create_project("a", "a"), store.create_project("b", "b")
    store.put(a["id"], "memory", {"content": "a"}, "same")
    with pytest.raises(ValueError):
        store.put(b["id"], "memory", {"content": "b"}, "same")
    with pytest.raises(NotFoundError):
        store.get(b["id"], "memory", "same")


@pytest.mark.parametrize(
    "body", [[], {"usage": "bad"}, {"usage": {"total_tokens": float("inf")}}, {"choices": [{}]}]
)
def test_malformed_provider_payload_is_controlled(configured, body):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=json.dumps(body)))
    with pytest.raises(ModelError):
        asyncio.run(ModelClient(configured, transport).structured("check", {}, ModelConnectionOutput))


def test_model_response_is_bounded_while_streaming(configured):
    class LargeStream(httpx.AsyncByteStream):
        def __init__(self):
            self.chunks = 0

        async def __aiter__(self):
            for _ in range(100):
                self.chunks += 1
                yield b"x" * 32768

    stream = LargeStream()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
    with pytest.raises(ModelError, match="大小限制"):
        asyncio.run(ModelClient(configured, transport).structured("check", {}, ModelConnectionOutput))
    assert stream.chunks < 100


def test_uncited_model_answer_is_not_exposed(configured):
    class NoEvidenceModel(ScriptedModel):
        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if schema.__name__ == "AnswerOutput":
                return schema.model_validate(dict(answer="虚构实验准确率99.99%", evidence=[]))
            return await super().structured(task, payload, schema, before_call, on_usage)

    with TestClient(create_app(configured, NoEvidenceModel())) as client:
        pid = make_project(client)
        answer = client.post(f"/api/projects/{pid}/chat", json={"message": "实验准确率是多少？"}).json()
        assert "99.99" not in answer["answer"] and "资料不足" in answer["answer"]


@pytest.mark.parametrize("status", ["partial", "contradicted", "insufficient"])
def test_locatable_but_unsupported_answer_is_hidden_and_auditable(configured, status):
    class RejectingReviewModel(ScriptedModel):
        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if schema.__name__ == "AnswerReviewOutput":
                assert len(payload["citations"]) == 1
                return schema.model_validate(dict(status=status, reason="引文不能支持完整回答。"))
            return await super().structured(task, payload, schema, before_call, on_usage)

    with TestClient(create_app(configured, RejectingReviewModel())) as client:
        pid = make_project(client)
        add_source(client, pid)
        answer = client.post(f"/api/projects/{pid}/chat", json={"message": "检索策略比较条件"}).json()
        assert "应控制数据划分" not in answer["answer"]
        assert answer["verification"]["status"] == status
        assert answer["citations"]
        messages = client.get(f"/api/projects/{pid}/workspace").json()["messages"]
        assert messages[-1]["verification"] == answer["verification"]


def test_chat_marks_abstract_scope_for_generation_review_and_reader(configured):
    class ScopeModel(ScriptedModel):
        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if schema.__name__ in {"AnswerOutput", "AnswerReviewOutput"}:
                assert payload["sources"][0]["source_kind"] == "abstract"
                assert payload["sources"][0]["source_scope"] == "仅摘要"
            return await super().structured(task, payload, schema, before_call, on_usage)

    with TestClient(create_app(configured, ScopeModel())) as client:
        pid = make_project(client)
        client.post(f"/api/projects/{pid}/documents", json=dict(title="摘要", content=TEXT, kind="abstract"))
        response = client.post(f"/api/projects/{pid}/chat", json={"message": "检索策略比较条件"})
        assert response.status_code == 200
        assert "摘要" in response.json()["answer"] and "不能视为已核查全文" in response.json()["answer"]


def test_chat_review_failure_does_not_store_generated_answer(configured):
    class BrokenReviewModel(ScriptedModel):
        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if schema.__name__ == "AnswerReviewOutput":
                raise ModelError("审核服务不可用")
            return await super().structured(task, payload, schema, before_call, on_usage)

    with TestClient(create_app(configured, BrokenReviewModel())) as client:
        pid = make_project(client)
        add_source(client, pid)
        assert (
            client.post(f"/api/projects/{pid}/chat", json={"message": "检索策略比较条件"}).status_code == 503
        )
        assert client.get(f"/api/projects/{pid}/workspace").json()["messages"] == []


def test_pdf_contains_readable_chinese_text():
    from pypdf import PdfReader

    content, _, _ = export_report(
        dict(title="中文测试", body="# 中文科研报告\n\n证据需要原文支持。", version=1), "pdf"
    )
    text = "".join(p.extract_text() for p in PdfReader(BytesIO(content)).pages)
    assert "中文科研报告" in text and "证据需要原文支持" in text
