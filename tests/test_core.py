import asyncio
import json
import time
from io import BytesIO

import httpx
import pytest
from docx import Document
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.db import NotFoundError, Store
from research_agent.evidence import bind_evidence, render_report
from research_agent.exports import export_report
from research_agent.llm import ModelClient, ModelError
from research_agent.schemas import PlanOutput

TEXT = "检索策略的比较需要采用相同的数据划分与候选数量。这是一份测试用材料。"


class ScriptedModel:
    """Deterministic integration double; no network or model-quality claim."""

    def __init__(self, invalid_citation=False, fail_once=None):
        self.invalid_citation = invalid_citation
        self.fail_once = fail_once
        self.calls = []

    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        if before_call:
            before_call()
        self.calls.append(schema.__name__)
        if self.fail_once == schema.__name__:
            self.fail_once = None
            raise ModelError("测试服务临时失败")
        if on_usage:
            on_usage(15)
        if schema.__name__ == "PlanOutput":
            value = dict(questions=["如何比较检索策略？"], queries=["检索策略"])
        elif schema.__name__ == "AnalysisOutput":
            chunk = payload["sources"][0]
            value = dict(
                claims=[
                    dict(
                        text="比较检索策略需要控制条件。",
                        evidence=[
                            dict(
                                chunk_id="invented" if self.invalid_citation else chunk["id"], quote=TEXT[:30]
                            )
                        ],
                    )
                ],
                gaps=[],
                follow_up_query="",
            )
        elif schema.__name__ == "ReviewOutput":
            value = dict(verdicts=[dict(claim_index=0, status="supported", reason="引用描述了比较条件。")])
        elif schema.__name__ == "ReportOutput":
            value = dict(
                title="测试研究报告",
                sections=[dict(heading="比较条件", text="需要控制数据划分。", claim_indices=[0])],
                limitations=["只有一份测试材料。"],
                next_steps=["收集独立实验。"],
            )
        elif schema.__name__ == "AnswerOutput":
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


def wait_run(client, pid, rid, states=("completed", "failed", "paused")):
    for _ in range(250):
        run = client.get(f"/api/projects/{pid}/runs/{rid}").json()
        if run["status"] in states:
            return run
        time.sleep(0.02)
    raise AssertionError(f"Task timed out: {run}")


def test_end_to_end_persistence_memory_and_exports(configured):
    model = ScriptedModel()
    app = create_app(configured, model)
    with TestClient(app) as client:
        pid = make_project(client)
        source = add_source(client, pid)
        duplicate = add_source(client, pid)
        assert source["id"] == duplicate["id"]
        response = client.post(
            f"/api/projects/{pid}/runs", json=dict(question="检索策略应该如何比较？", mode="research")
        )
        assert response.status_code == 202
        run = wait_run(client, pid, response.json()["id"])
        assert run["status"] == "completed", run
        assert run["model_calls"] == 4 and run["tokens_used"] == 60
        workspace = client.get(f"/api/projects/{pid}/workspace").json()
        assert len(workspace["reports"]) == 1
        assert workspace["claims"][0]["status"] == "supported"
        assert workspace["memories"][0]["status"] == "proposed"
        report = workspace["reports"][0]
        assert TEXT[:30] in report["body"]
        assert source["id"] in report["body"]
        for fmt, signature in (("md", b"#"), ("pdf", b"%PDF"), ("docx", b"PK"), ("html", b"<!doctype")):
            result = client.get(f"/api/projects/{pid}/reports/{report['id']}/export?format={fmt}")
            assert result.status_code == 200 and result.content.startswith(signature)
        cid = workspace["claims"][0]["id"]
        review_token = client.get(f"/api/projects/{pid}/claims/{cid}/review-context").json()["review_token"]
        assert (
            client.patch(
                f"/api/projects/{pid}/claims/{cid}",
                json={
                    "status": "partial",
                    "reason": "人工收紧适用条件",
                    "expected_review_token": review_token,
                },
            ).status_code
            == 200
        )
        updated = client.get(f"/api/projects/{pid}/workspace").json()
        assert updated["reports"][0]["metadata"]["review_state"] == "evidence_changed"
        edit = client.patch(
            f"/api/projects/{pid}/reports/{report['id']}", json={"body": "# 人工修改\n\n需要复核"}
        ).json()
        assert edit["version"] == 2 and edit["id"] != report["id"]
        chat = client.post(f"/api/projects/{pid}/chat", json={"message": "检索策略比较条件"})
        assert chat.status_code == 200 and chat.json()["citations"]
        backup = client.get(f"/api/projects/{pid}/export")
        assert backup.json()["schema_version"] == 1
    with TestClient(create_app(configured, model)) as client:
        assert len(client.get(f"/api/projects/{pid}/workspace").json()["reports"]) == 2


def test_hallucinated_citation_cannot_be_supported(configured):
    with TestClient(create_app(configured, ScriptedModel(invalid_citation=True))) as client:
        pid = make_project(client)
        add_source(client, pid)
        run = client.post(f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research")).json()
        assert wait_run(client, pid, run["id"])["status"] == "completed"
        claim = client.get(f"/api/projects/{pid}/workspace").json()["claims"][0]
        assert claim["status"] == "insufficient" and claim["evidence"] == []
        assert (
            client.patch(
                f"/api/projects/{pid}/claims/{claim['id']}", json=dict(status="supported", reason="无依据")
            ).status_code
            == 422
        )


def test_failure_resume_uses_checkpoint(configured):
    model = ScriptedModel(fail_once="ReviewOutput")
    with TestClient(create_app(configured, model)) as client:
        pid = make_project(client)
        add_source(client, pid)
        run = client.post(f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research")).json()
        assert wait_run(client, pid, run["id"])["status"] == "failed"
        response = client.post(f"/api/projects/{pid}/runs/{run['id']}/resume")
        assert response.status_code == 200, response.text
        assert wait_run(client, pid, run["id"])["status"] == "completed"
        assert model.calls.count("PlanOutput") == 1
        assert model.calls.count("AnalysisOutput") == 1
        assert model.calls.count("ReviewOutput") == 2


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
        assert (
            client.post(f"/api/projects/{pid}/runs", json=dict(question="检索", mode="research")).status_code
            == 503
        )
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
                "choices": [{"message": {"content": json.dumps({"questions": ["问题"], "queries": []})}}],
                "usage": {"total_tokens": 20},
            },
        )

    client = ModelClient(configured, httpx.MockTransport(response))
    result = asyncio.run(client.structured("plan", {}, PlanOutput))
    assert result.questions == ["问题"] and len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}


def test_model_adapter_does_not_echo_upstream_secrets(configured):
    client = ModelClient(
        configured, httpx.MockTransport(lambda _: httpx.Response(401, text="secret-test-key"))
    )
    with pytest.raises(ModelError) as exc:
        asyncio.run(client.structured("plan", {}, PlanOutput))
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


class SlowModel(ScriptedModel):
    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        if schema.__name__ == "PlanOutput":
            await asyncio.sleep(0.2)
        return await super().structured(task, payload, schema, before_call, on_usage)


def test_pause_resume_and_cancellation(configured):
    model = SlowModel()
    with TestClient(create_app(configured, model)) as client:
        pid = make_project(client)
        add_source(client, pid)
        run = client.post(f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research")).json()
        assert client.post(f"/api/projects/{pid}/runs/{run['id']}/pause").json()["status"] == "paused"
        for _ in range(100):
            resumed = client.post(f"/api/projects/{pid}/runs/{run['id']}/resume")
            if resumed.status_code == 200:
                break
            assert resumed.status_code == 409
            time.sleep(0.02)
        assert resumed.status_code == 200
        assert wait_run(client, pid, run["id"])["status"] == "completed"
        assert model.calls.count("PlanOutput") == 1
        second = client.post(
            f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research")
        ).json()
        assert client.post(f"/api/projects/{pid}/runs/{second['id']}/cancel").json()["status"] == "cancelled"
        time.sleep(0.3)
        assert client.get(f"/api/projects/{pid}/runs/{second['id']}").json()["status"] == "cancelled"
        assert len(client.get(f"/api/projects/{pid}/workspace").json()["reports"]) == 1


def test_budget_covers_retries(configured):
    model = ScriptedModel(fail_once="ReviewOutput")
    with TestClient(create_app(configured, model)) as client:
        pid = make_project(client)
        add_source(client, pid)
        run = client.post(
            f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research", max_model_calls=4)
        ).json()
        assert wait_run(client, pid, run["id"])["status"] == "failed"
        assert client.post(f"/api/projects/{pid}/runs/{run['id']}/resume").status_code == 200
        result = wait_run(client, pid, run["id"])
        assert result["status"] == "failed" and result["model_calls"] == 4
        assert "预算" in result["error"]
        assert client.post(f"/api/projects/{pid}/runs/{run['id']}/resume").status_code == 409


def test_restart_marks_unfinished_task_paused(configured):
    app = create_app(configured, ScriptedModel())
    store = app.state.store
    project = store.create_project("恢复课题", "检索策略")
    run = store.put(project["id"], "run", dict(status="running", stage="analyzing", events=[]))
    with TestClient(app) as client:
        recovered = client.get(f"/api/projects/{project['id']}/runs/{run['id']}").json()
        assert recovered["status"] == "paused"
        assert "重启" in recovered["events"][-1]["message"]


class SlowReportModel(ScriptedModel):
    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        if schema.__name__ == "ReportOutput":
            await asyncio.sleep(0.3)
        return await super().structured(task, payload, schema, before_call, on_usage)


def test_human_review_during_generation_is_preserved(configured):
    with TestClient(create_app(configured, SlowReportModel())) as client:
        pid = make_project(client)
        add_source(client, pid)
        run = client.post(f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research")).json()
        for _ in range(200):
            current = client.get(f"/api/projects/{pid}/runs/{run['id']}").json()
            if current["stage"] == "writing":
                break
            time.sleep(0.01)
        assert current["stage"] == "writing"
        claim = client.get(f"/api/projects/{pid}/workspace").json()["claims"][0]
        review_token = client.get(f"/api/projects/{pid}/claims/{claim['id']}/review-context").json()[
            "review_token"
        ]
        client.patch(
            f"/api/projects/{pid}/claims/{claim['id']}",
            json=dict(status="partial", reason="人工新增适用条件", expected_review_token=review_token),
        )
        assert wait_run(client, pid, run["id"])["status"] == "completed"
        report = client.get(f"/api/projects/{pid}/workspace").json()["reports"][0]
        assert report["metadata"]["review_state"] == "evidence_changed"
        assert "人工新增适用条件" in report["body"]


@pytest.mark.parametrize(
    "body", [[], {"usage": "bad"}, {"usage": {"total_tokens": float("inf")}}, {"choices": [{}]}]
)
def test_malformed_provider_payload_is_controlled(configured, body):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=json.dumps(body)))
    with pytest.raises(ModelError):
        asyncio.run(ModelClient(configured, transport).structured("plan", {}, PlanOutput))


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
        asyncio.run(ModelClient(configured, transport).structured("plan", {}, PlanOutput))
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


def test_public_pdf_read_and_explicit_abstract_fallback(configured, monkeypatch):
    from research_agent.documents import ParsedDocument
    from research_agent.sources import SourceError

    async def search(query, limit=8, api_key=""):
        return [
            dict(
                title=f"论文{i}",
                url=f"https://arxiv.org/abs/2601.0000{i}",
                abstract=TEXT,
                authors=[],
                year=2026,
                doi="",
                provider="arXiv",
            )
            for i in (1, 2)
        ]

    async def fetch(url):
        if url.endswith("2"):
            raise SourceError("模拟不可访问的PDF")
        return ParsedDocument("论文1", "[第 1 页]\n" + TEXT, "pdf", {"content_scope": "full_text"})

    monkeypatch.setattr("research_agent.sources.search_papers", search)
    monkeypatch.setattr("research_agent.sources.fetch_document", fetch)
    with TestClient(create_app(configured, ScriptedModel())) as client:
        pid = make_project(client)
        run = client.post(
            f"/api/projects/{pid}/runs", json=dict(question="检索策略", mode="research", allow_web=True)
        ).json()
        assert wait_run(client, pid, run["id"])["status"] == "completed"
        result = client.get(f"/api/projects/{pid}/workspace").json()
        assert {d["kind"] for d in result["documents"]} == {"pdf", "abstract"}
        assert "仅摘要" in result["reports"][0]["body"]


def test_generated_links_removed_in_all_report_sections():
    fake = "https://fabricated.example/fake"
    output = dict(
        title=fake,
        sections=[dict(heading=fake, text=fake, claim_indices=[0])],
        limitations=[fake],
        next_steps=[fake],
    )
    claim = dict(text=fake, status="supported", reason=fake, evidence=[])
    doc = dict(id="d", title="网页", url="https://example.org", kind="web", created_at="2026-01-01")
    report = render_report(output, [claim], [doc], "research")
    assert fake not in report
    assert "未确认论文全文" in report


def test_pdf_contains_readable_chinese_text():
    from pypdf import PdfReader

    content, _, _ = export_report(
        dict(title="中文测试", body="# 中文科研报告\n\n证据需要原文支持。", version=1), "pdf"
    )
    text = "".join(p.extract_text() for p in PdfReader(BytesIO(content)).pages)
    assert "中文科研报告" in text and "证据需要原文支持" in text
