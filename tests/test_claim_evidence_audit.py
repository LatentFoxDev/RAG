import threading
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from research_agent.api import create_app
from research_agent.claim_evidence_audit import ClaimEvidenceAuditOutput
from research_agent.config import Settings
from research_agent.db import Store
from research_agent.evidence import bind_evidence

TEXT = "研究仅在数据集 A 中比较方法，实验结果说明在该条件下准确率为 80%。"
TEXT2 = "另一项实验的对照组使用数据集 B，不能据此推断所有数据集都有效。"


class AuditModel:
    def __init__(self, verdicts=None, mutate=None):
        self.verdicts = verdicts
        self.mutate = mutate
        self.calls = 0

    async def structured(self, task, payload, schema, **kwargs):
        self.calls += 1
        assert schema.__name__ == "ClaimEvidenceAuditOutput"
        assert payload["claim"] == "方法在全部数据集上均有效。"
        assert all(source["quote"] in source["full_chunk_text"] for source in payload["sources"])
        if self.mutate:
            self.mutate()
        return schema.model_validate(
            {
                "assessments": self.verdicts
                or [
                    {"evidence_index": 1, "status": "contradicted", "reason": "仅有数据集 B 的限制。"},
                    {"evidence_index": 0, "status": "partial", "reason": "只涉及数据集 A。"},
                ]
            }
        )


@pytest.fixture
def setup(tmp_path):
    model = AuditModel()
    settings = Settings(
        _env_file=None, data_dir=tmp_path, model_name="fixture", model_api_key=SecretStr("fixture")
    )
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"title": "测试", "question": "研究问题"}).json()["id"]
        for title, text in (("论文 A", TEXT), ("论文 B", TEXT2)):
            assert (
                client.post(
                    f"/api/projects/{pid}/documents", json={"title": title, "content": text}
                ).status_code
                == 201
            )
        chunks = app.state.store.list(pid, "chunk")
        evidence, errors = bind_evidence(
            [{"chunk_id": chunks[0]["id"], "quote": TEXT}, {"chunk_id": chunks[1]["id"], "quote": TEXT2}],
            chunks,
        )
        assert not errors
        claim = app.state.store.put(
            pid,
            "claim",
            {
                "text": "方法在全部数据集上均有效。",
                "evidence": evidence,
                "status": "supported",
                "reason": "人工记录",
                "reviewed_by": "human",
            },
        )
        yield app, client, pid, claim, model


def test_per_citation_audit_keeps_human_review_and_detects_staleness(setup):
    app, client, pid, claim, model = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    response = client.post(url)
    assert response.status_code == 201, response.text
    audit = response.json()
    assert audit["current"] and audit["reviewed_by"] == "model"
    assert [row["status"] for row in audit["assessments"]] == ["partial", "contradicted"]
    assert [row["evidence"]["document_id"] for row in audit["assessments"]] == [
        e["document_id"] for e in claim["evidence"]
    ]
    assert app.state.store.get(pid, "claim", claim["id"])["reviewed_by"] == "human"
    assert client.get(url).json()[0]["current"]
    assert client.get(f"/api/projects/{pid}/export").json()["claim_evidence_audits"][0]["id"] == audit["id"]
    app.state.store.update(pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": "这段资料已发生变化。"})
    assert client.get(url).json()[0]["current"] is False
    assert client.post(url).status_code == 422
    assert model.calls == 1


@pytest.mark.parametrize(
    "verdicts",
    [
        [{"evidence_index": 0, "status": "supported", "reason": "不完整"}],
        [
            {"evidence_index": 0, "status": "supported", "reason": "一"},
            {"evidence_index": 0, "status": "supported", "reason": "二"},
        ],
        [
            {"evidence_index": 0, "status": "supported", "reason": "一"},
            {"evidence_index": 2, "status": "supported", "reason": "二"},
        ],
    ],
)
def test_missing_duplicate_or_unknown_model_verdict_is_not_saved(setup, verdicts):
    app, client, pid, claim, model = setup
    model.verdicts = verdicts
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    assert client.post(url).status_code == 503
    assert client.get(url).json() == []
    assert app.state.store.get(pid, "claim", claim["id"])["reviewed_by"] == "human"


def test_concurrent_source_change_prevents_publishing(setup):
    app, client, pid, claim, model = setup
    model.mutate = lambda: app.state.store.update(
        pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 变更。"}
    )
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    assert client.post(url).status_code == 422
    assert client.get(url).json() == []


def test_legacy_duplicate_quote_is_marked_ambiguous_and_bad_span_rejected(setup):
    app, client, pid, claim, model = setup
    eid = claim["evidence"][0]["chunk_id"]
    app.state.store.update(pid, "chunk", eid, {"text": TEXT + "\n" + TEXT})
    first = {k: v for k, v in claim["evidence"][0].items() if k != "chunk_span"}
    app.state.store.update(pid, "claim", claim["id"], {"evidence": [first, claim["evidence"][1]]})
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    response = client.post(url)
    assert response.status_code == 201, response.text
    assert response.json()["assessments"][0]["position_ambiguous"] is True
    app.state.store.update(pid, "claim", claim["id"], {"evidence": claim["evidence"]})
    assert client.post(url).status_code == 422


def test_cross_project_claim_and_missing_evidence_fail_before_model(setup):
    app, client, pid, claim, model = setup
    other = client.post("/api/projects", json={"title": "其他课题", "question": "其他问题"}).json()["id"]
    assert client.post(f"/api/projects/{other}/claims/{claim['id']}/evidence-audits").status_code == 404
    app.state.store.update(pid, "claim", claim["id"], {"evidence": []})
    assert client.post(f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits").status_code == 422
    assert model.calls == 0


def test_repeated_quote_remains_ambiguous_even_when_first_span_is_recorded(setup):
    app, client, pid, claim, _ = setup
    eid = claim["evidence"][0]["chunk_id"]
    chunk = app.state.store.update(pid, "chunk", eid, {"text": TEXT + "\n" + TEXT})
    bound, errors = bind_evidence([{"chunk_id": eid, "quote": TEXT}], [chunk])
    assert not errors and bound[0]["chunk_span"]["match_count"] == 2
    app.state.store.update(pid, "claim", claim["id"], {"evidence": [bound[0], claim["evidence"][1]]})
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    response = client.post(url)
    assert response.status_code == 201, response.text
    assert response.json()["assessments"][0]["position_ambiguous"] is True


def test_deleted_source_marks_previous_audit_stale(setup):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    assert client.post(url).status_code == 201
    # Only the isolated test database is modified; no user files are removed.
    with app.state.store.connect() as connection:
        connection.execute("DELETE FROM records WHERE id = ?", (claim["evidence"][0]["document_id"],))
    assert client.get(url).json()[0]["current"] is False
    assert client.post(url).status_code == 404


def test_human_review_context_is_bound_to_original_claim_and_full_source(setup):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    context = client.get(url + "/review-context").json()
    assert context["claim"]["text"] == claim["text"]
    assert context["sources"][0]["full_chunk_text"] == TEXT
    assert context["sources"][0]["evidence"]["quote"] == TEXT
    assert context["sources"][0]["citation_valid"]
    token = context["review_token"]
    app.state.store.update(pid, "claim", claim["id"], {"text": "这是自动研究恢复后更新的主张。"})
    response = client.patch(
        url, json={"status": "partial", "reason": "审阅的是旧文本", "expected_review_token": token}
    )
    assert response.status_code == 409
    assert app.state.store.get(pid, "claim", claim["id"])["reason"] == "人工记录"
    assert not app.state.store.list(pid, "audit")


@pytest.mark.parametrize("change", ["chunk", "document", "review"])
def test_human_review_rejects_stale_source_or_competing_review(setup, change):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    if change == "chunk":
        app.state.store.update(pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 补充内容。"})
    elif change == "document":
        app.state.store.update(pid, "document", claim["evidence"][0]["document_id"], {"title": "变更标题"})
    else:
        app.state.store.update(pid, "claim", claim["id"], {"reason": "其他人已审阅"})
    assert (
        client.patch(
            url, json={"status": "partial", "reason": "旧审阅", "expected_review_token": token}
        ).status_code
        == 409
    )


def test_human_review_missing_token_and_no_evidence(setup):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    assert client.patch(url, json={"status": "partial", "reason": "旧客户端"}).status_code == 422
    app.state.store.update(pid, "claim", claim["id"], {"evidence": []})
    context = client.get(url + "/review-context").json()
    assert context["sources"] == []
    token = context["review_token"]
    assert (
        client.patch(
            url, json={"status": "supported", "reason": "无证据", "expected_review_token": token}
        ).status_code
        == 422
    )
    result = client.patch(
        url, json={"status": "insufficient", "reason": "没有证据", "expected_review_token": token}
    )
    assert result.status_code == 200
    assert result.json()["reviewed_by"] == "human"
    assert app.state.store.list(pid, "audit")[-1]["action"] == "claim_reviewed"


@pytest.mark.parametrize("reason", ["  ", "\n\t", "\u2003\u3000"])
def test_human_review_rejects_whitespace_reason_without_writing(setup, reason):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    previous_audits = app.state.store.list(pid, "audit")
    response = client.patch(url, json={"status": "partial", "reason": reason, "expected_review_token": token})
    assert response.status_code == 422
    assert app.state.store.get(pid, "claim", claim["id"]) == claim
    assert app.state.store.list(pid, "audit") == previous_audits


def test_human_review_trims_reason_and_model_verdict_rejects_whitespace(setup):
    app, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    response = client.patch(
        url, json={"status": "partial", "reason": "  数据集范围不足。  ", "expected_review_token": token}
    )
    assert response.status_code == 200
    assert response.json()["reason"] == "数据集范围不足。"
    assert app.state.store.list(pid, "audit")[-1]["after"]["reason"] == "数据集范围不足。"
    with pytest.raises(ValidationError):
        ClaimEvidenceAuditOutput.model_validate(
            {"assessments": [{"evidence_index": 0, "status": "supported", "reason": "\u2003  "}]}
        )
    result = ClaimEvidenceAuditOutput.model_validate(
        {"assessments": [{"evidence_index": 0, "status": "partial", "reason": "  有限定条件。  "}]}
    )
    assert result.assessments[0].reason == "有限定条件。"


def test_reason_length_limits_still_apply_after_whitespace_trimming(setup):
    _, client, pid, claim, _ = setup
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    assert (
        client.patch(
            url, json={"status": "partial", "reason": "字" * 6001, "expected_review_token": token}
        ).status_code
        == 422
    )
    with pytest.raises(ValidationError):
        ClaimEvidenceAuditOutput.model_validate(
            {"assessments": [{"evidence_index": 0, "status": "supported", "reason": "字" * 2001}]}
        )


def _related_reports(store, pid, cid):
    first = store.put(
        pid, "report", {"body": "版本一", "metadata": {"claim_ids": [cid], "review_state": "original"}}
    )
    second = store.put(
        pid, "report", {"body": "版本二", "metadata": {"claim_ids": [cid], "review_state": "original"}}
    )
    other = store.put(
        pid, "report", {"body": "其他", "metadata": {"claim_ids": ["other"], "review_state": "original"}}
    )
    return first, second, other


def test_review_claim_audit_and_all_report_versions_commit_together(setup):
    app, client, pid, claim, _ = setup
    store = app.state.store
    first, second, other = _related_reports(store, pid, claim["id"])
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    response = client.patch(
        url, json={"status": "partial", "reason": "人工补充条件", "expected_review_token": token}
    )
    assert response.status_code == 200
    for original in (first, second):
        report = store.get(pid, "report", original["id"])
        assert report["body"] == original["body"]
        assert report["metadata"]["review_state"] == "evidence_changed"
    assert store.get(pid, "report", other["id"]) == other
    assert store.list(pid, "audit")[-1]["after"]["reason"] == "人工补充条件"


def test_review_failure_rolls_back_claim_audit_and_reports(setup, monkeypatch):
    app, client, pid, claim, _ = setup
    store = app.state.store
    reports = _related_reports(store, pid, claim["id"])
    before_audit = store.list(pid, "audit")
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    original = store.put_many_in_transaction

    def fail_after_writes(connection, project_id, items):
        original(connection, project_id, items)
        raise RuntimeError("模拟事务中断")

    monkeypatch.setattr(store, "put_many_in_transaction", fail_after_writes)
    with pytest.raises(RuntimeError, match="模拟事务中断"):
        client.patch(url, json={"status": "partial", "reason": "应回滚", "expected_review_token": token})
    assert store.get(pid, "claim", claim["id"]) == claim
    assert store.list(pid, "audit") == before_audit
    assert [store.get(pid, "report", item["id"]) for item in reports] == list(reports)


def test_context_reads_one_sqlite_snapshot_with_an_independent_store(setup, monkeypatch):
    app, client, pid, claim, _ = setup
    store = app.state.store
    competitor = Store(store.path)
    original = store.get_in_transaction
    changed = False

    def interleave(connection, project_id, kind, record_id):
        nonlocal changed
        value = original(connection, project_id, kind, record_id)
        if kind == "claim" and not changed:
            changed = True
            competitor.update(pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 外部更新。"})
        return value

    monkeypatch.setattr(store, "get_in_transaction", interleave)
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    context = client.get(url + "/review-context").json()
    assert context["sources"][0]["full_chunk_text"] == TEXT
    assert competitor.get(pid, "chunk", claim["evidence"][0]["chunk_id"])["text"] == TEXT + " 外部更新。"
    assert (
        client.patch(
            url,
            json={"status": "partial", "reason": "旧快照", "expected_review_token": context["review_token"]},
        ).status_code
        == 409
    )


def test_review_holds_sqlite_write_reservation_across_token_check(setup, monkeypatch):
    app, client, pid, claim, _ = setup
    store = app.state.store
    competitor = Store(store.path)
    original = store.put_many_in_transaction
    started, done = threading.Event(), threading.Event()

    def compete():
        started.set()
        competitor.update(pid, "claim", claim["id"], {"reason": "另一个连接随后更新"})
        done.set()

    thread = threading.Thread(target=compete)

    def interleave(connection, project_id, items):
        thread.start()
        assert started.wait(3)
        time.sleep(0.1)
        assert not done.is_set()
        return original(connection, project_id, items)

    monkeypatch.setattr(store, "put_many_in_transaction", interleave)
    url = f"/api/projects/{pid}/claims/{claim['id']}"
    token = client.get(url + "/review-context").json()["review_token"]
    response = client.patch(
        url, json={"status": "partial", "reason": "首次人工判断", "expected_review_token": token}
    )
    assert response.status_code == 200
    thread.join(timeout=5)
    assert done.is_set()
    current = competitor.get(pid, "claim", claim["id"])
    assert current["status"] == "partial" and current["reviewed_by"] == "human"
    assert current["reason"] == "另一个连接随后更新"


def test_model_audit_detects_independent_store_change_during_call(setup):
    app, client, pid, claim, model = setup
    competitor = Store(app.state.store.path)
    model.mutate = lambda: competitor.update(
        pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 外部写入。"}
    )
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    assert client.post(url).status_code == 422
    assert client.get(url).json() == []


def test_model_audit_holds_write_reservation_until_record_is_saved(setup, monkeypatch):
    app, client, pid, claim, _ = setup
    store = app.state.store
    competitor = Store(store.path)
    original = store.put_many_in_transaction
    started, done = threading.Event(), threading.Event()

    def compete():
        started.set()
        competitor.update(pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 后续修改。"})
        done.set()

    thread = threading.Thread(target=compete)

    def interleave(connection, project_id, items):
        thread.start()
        assert started.wait(3)
        time.sleep(0.1)
        assert not done.is_set()
        return original(connection, project_id, items)

    monkeypatch.setattr(store, "put_many_in_transaction", interleave)
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    response = client.post(url)
    assert response.status_code == 201 and response.json()["current"] is True
    thread.join(timeout=5)
    assert done.is_set()
    assert client.get(url).json()[0]["current"] is False


def test_model_audit_history_reads_a_consistent_sqlite_snapshot(setup, monkeypatch):
    app, client, pid, claim, _ = setup
    store = app.state.store
    url = f"/api/projects/{pid}/claims/{claim['id']}/evidence-audits"
    assert client.post(url).status_code == 201
    competitor = Store(store.path)
    original = store.get_in_transaction
    changed = False

    def interleave(connection, project_id, kind, record_id):
        nonlocal changed
        value = original(connection, project_id, kind, record_id)
        if kind == "claim" and not changed:
            changed = True
            competitor.update(
                pid, "chunk", claim["evidence"][0]["chunk_id"], {"text": TEXT + " 其他连接写入。"}
            )
        return value

    monkeypatch.setattr(store, "get_in_transaction", interleave)
    assert client.get(url).json()[0]["current"] is True
    assert client.get(url).json()[0]["current"] is False
