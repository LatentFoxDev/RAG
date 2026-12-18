import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from reportlab.pdfgen.canvas import Canvas

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelError
from research_agent.retrieval_snapshots import corpus_revision, create_snapshot

TEXT = "The relevant information is easier to use at the beginning or end of a long context."


class AnswerModel:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.on_generate = None
        self.started = None
        self.finish = None

    async def structured(self, task, payload, schema, **kwargs):
        self.calls.append((payload, kwargs))
        if kwargs.get("before_call"):
            kwargs["before_call"]()
        if self.fail:
            self.fail = False
            raise ModelError("测试模型暂不可用")
        if schema.__name__ == "VisualAnswerOutput":
            if self.on_generate:
                self.on_generate()
            if self.started:
                self.started.set()
                assert await asyncio.to_thread(self.finish.wait, 8)
            source = payload["sources"][0]
            return schema.model_validate(
                {
                    "status": "answerable",
                    "claims": [
                        {
                            "text": "两端的信息较易被利用。",
                            "references": [
                                {
                                    "source_id": source["source_id"],
                                    "quote": "" if source["kind"] == "page_image" else source["text"][:40],
                                }
                            ],
                        }
                    ],
                }
            )
        return schema.model_validate(
            {
                "verdicts": [
                    {"claim_index": i, "status": "supported", "reason": "测试引用支持该句。"}
                    for i in range(len(payload["answer_claims"]))
                ]
            }
        )


@pytest.fixture
def workspace(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_name="fixture",
        model_api_key=SecretStr("fixture-only"),
        model_base_url="https://model.example/v1",
    )
    model = AnswerModel()
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"title": "课题", "question": "位置效应"}).json()["id"]
        doc = client.post(f"/api/projects/{pid}/documents", json={"title": "论文", "content": TEXT}).json()
        yield client, app, pid, doc, model


def retrieve(client, pid):
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "information context"})
    assert response.status_code == 200, response.text
    return response.json()


def answer(client, pid, snapshot):
    return client.post(f"/api/projects/{pid}/answer-from-retrieval", json={"snapshot_id": snapshot})


def test_delete_conversation_is_scoped_and_removes_all_its_snapshots(workspace):
    client, app, pid, doc, _ = workspace
    base = f"/api/projects/{pid}"
    other = app.state.store.create_project("另一个课题", "测试")["id"]
    first, second = [client.post(f"{base}/conversations").json()["id"] for _ in range(2)]

    def search(cid):
        return client.post(
            f"{base}/retrieve/unified", json={"conversation_id": cid, "query": "context"}
        ).json()["snapshot_id"]

    answered = search(first)
    assert answer(client, pid, answered).is_success
    pending = search(first)
    app.state.store.save_chat(pid, second, "问题", {"answer": "保留"})
    keep = search(second)
    assert client.delete(f"/api/projects/{other}/conversations/{first}").status_code == 404
    assert client.delete(f"{base}/conversations/{doc['id']}").status_code == 404
    assert client.delete(f"{base}/conversations/{first}").is_success
    assert client.delete(f"{base}/conversations/{first}").status_code == 404
    for snapshot in (answered, pending):
        assert answer(client, pid, snapshot).status_code == 404
    assert client.get(f"{base}/conversations/{second}/retrieval").json()["snapshot_id"] == keep
    data = client.get(f"{base}/workspace").json()
    assert [c["id"] for c in data["conversations"]] == [second]
    assert [m["content"] for m in data["messages"]] == ["问题", "保留"]
    assert [d["id"] for d in data["documents"]] == [doc["id"]]


def test_delete_legacy_keeps_independent_search_and_named_conversation(workspace):
    client, app, pid, _, _ = workspace
    base = f"/api/projects/{pid}/conversations"
    cid = client.post(base).json()["id"]
    app.state.store.save_chat(pid, cid, "问题", {"answer": "保留"})
    app.state.store.put(pid, "message", {"role": "user", "content": "旧消息"})
    sid = retrieve(client, pid)["snapshot_id"]
    assert answer(client, pid, sid).is_success
    other = retrieve(client, pid)["snapshot_id"]
    assert client.delete(f"{base}/legacy").is_success
    assert client.delete(f"{base}/legacy").status_code == 404
    assert answer(client, pid, sid).status_code == 404
    assert [m["conversation_id"] for m in app.state.store.list(pid, "message")] == [cid, cid]
    assert [s["id"] for s in app.state.store.list(pid, "retrieval_snapshot")] == [other]


def test_delete_project_removes_assets_and_indexes_only_in_its_scope(workspace):
    client, app, pid, doc, _ = workspace
    store = app.state.store
    other = store.create_project("保留课题", "测试")["id"]
    other_doc = client.post(
        f"/api/projects/{other}/documents", json={"title": "保留", "content": TEXT}
    ).json()
    chunk = store.list(pid, "chunk")[0]["id"]
    with store.connect() as conn:
        for project, document in ((pid, doc["id"]), (other, other_doc["id"])):
            args = (project, document)
            conn.execute("INSERT INTO pdf_assets VALUES (?, ?, 'hash', X'00', 1)", args)
            conn.execute("INSERT INTO pdf_pages VALUES (?, ?, 1, 'text')", args)
            conn.execute("INSERT INTO visual_page_vectors VALUES (?, ?, 1, 'm', 'h', 'r', 'i', '[]')", args)
            conn.execute(
                "INSERT INTO visual_page_multivectors VALUES (?, ?, 1, 'm', 'h', 'r', 'i', 1, 1, X'00')",
                args,
            )
    assert client.delete(f"/api/projects/{pid}").is_success
    assert client.delete(f"/api/projects/{pid}").status_code == 404
    assert client.get(f"/api/projects/{pid}/workspace").status_code == 404
    assert client.get(f"/api/projects/{other}/workspace").json()["documents"][0]["id"] == other_doc["id"]
    with store.connect() as conn:
        for table in (
            "records",
            "pdf_assets",
            "pdf_pages",
            "visual_page_vectors",
            "visual_page_multivectors",
        ):
            assert conn.execute(f"SELECT DISTINCT project_id FROM {table}").fetchall() == [(other,)]
        assert not conn.execute("SELECT 1 FROM chunk_lexical_stats WHERE chunk_id=?", (chunk,)).fetchone()
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_answer_uses_exact_snapshot_without_retrieving_and_replays_after_restart(workspace, monkeypatch):
    client, app, pid, doc, model = workspace
    retrieval = retrieve(client, pid)

    async def forbidden(*args, **kwargs):
        pytest.fail("Answering an existing snapshot must not retrieve again")

    monkeypatch.setattr(app.state.text_retrieval, "retrieve", forbidden)
    response = answer(client, pid, retrieval["snapshot_id"])
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["snapshot_id"] == retrieval["snapshot_id"]
    assert data["answer_trace"]["retrieval_reused"] is True
    assert data["answer_trace"]["retrieval"] == retrieval["trace"]
    assert data["used_sources"][0]["text"] == TEXT
    assert data["citations"][0]["document_id"] == doc["id"]
    assert model.calls[0][0]["question"] == "information context"
    assert model.calls[0][0]["history"] == []
    assert len(model.calls) == 2
    assert answer(client, pid, retrieval["snapshot_id"]).json() == data
    assert len(model.calls) == 2
    messages = app.state.store.list(pid, "message")
    assert len(messages) == 2
    assert messages[-1]["used_sources"] == data["used_sources"]
    with TestClient(create_app(app.state.settings, model)) as restarted:
        assert answer(restarted, pid, retrieval["snapshot_id"]).json() == data
    assert len(model.calls) == 2


def test_snapshot_is_project_scoped_and_does_not_accept_client_sources(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    other = client.post("/api/projects", json={"title": "其他", "question": "隔离"}).json()["id"]
    assert answer(client, other, sid).status_code == 404
    assert answer(client, pid, "0" * 32).status_code == 404
    assert (
        client.post(
            f"/api/projects/{pid}/answer-from-retrieval",
            json={
                "snapshot_id": sid,
                "question": "different question",
                "sources": [{"text": "invented"}],
            },
        ).status_code
        == 422
    )
    assert not model.calls


@pytest.mark.parametrize("change", ["chunk", "document", "delete", "new_document", "expired"])
def test_stale_sources_and_expired_snapshots_fail_before_model_call(workspace, change):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    store = app.state.store
    if change == "chunk":
        chunk = store.list(pid, "chunk")[0]
        store.update(pid, "chunk", chunk["id"], {"text": "changed evidence"})
    elif change == "document":
        store.update(pid, "document", doc["id"], {"title": "changed title"})
    elif change == "delete":
        with store.connect() as conn:
            conn.execute("DELETE FROM records WHERE project_id=? AND id=?", (pid, doc["id"]))
    elif change == "new_document":
        client.post(f"/api/projects/{pid}/documents", json={"title": "new", "content": "new evidence"})
    else:
        store.update(
            pid,
            "retrieval_snapshot",
            sid,
            {
                "expires_at": (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),
            },
        )
    response = answer(client, pid, sid)
    assert response.status_code == 409, response.text
    assert not model.calls
    assert store.list(pid, "message") == []


def test_failure_releases_lease_and_retry_does_not_create_partial_messages(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    model.fail = True
    assert answer(client, pid, sid).status_code == 503
    assert app.state.store.list(pid, "message") == []
    assert app.state.store.get(pid, "retrieval_snapshot", sid)["lease"] is None
    assert answer(client, pid, sid).status_code == 200
    assert len(app.state.store.list(pid, "message")) == 2


def test_deadline_releases_lease_without_committing_partial_answer(workspace, monkeypatch):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]

    async def never_completes(*args, **kwargs):
        await asyncio.sleep(100)

    monkeypatch.setattr("research_agent.retrieval_snapshots.ANSWER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr("research_agent.visual_answer.answer_from_sources", never_completes)
    assert answer(client, pid, sid).status_code == 503
    assert app.state.store.get(pid, "retrieval_snapshot", sid)["lease"] is None
    assert app.state.store.list(pid, "message") == []


def test_source_change_during_generation_prevents_answer_commit(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    model.on_generate = lambda: app.state.store.update(pid, "document", doc["id"], {"content": "changed"})
    response = answer(client, pid, sid)
    assert response.status_code == 409, response.text
    assert app.state.store.list(pid, "message") == []
    snapshot = app.state.store.get(pid, "retrieval_snapshot", sid)
    assert snapshot["lease"] is None and snapshot["answer_result"] is None


def test_concurrent_duplicate_cannot_call_model_twice(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    model.started, model.finish = threading.Event(), threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(answer, client, pid, sid)
        try:
            assert model.started.wait(5)
            # A second app has a different Store and event loop: the lease must
            # be enforced by SQLite rather than a process-local asyncio lock.
            with TestClient(create_app(app.state.settings, model)) as second_worker:
                duplicate = answer(second_worker, pid, sid)
            assert duplicate.status_code == 423
            assert len(model.calls) == 1
        finally:
            model.finish.set()
        assert first.result(timeout=10).status_code == 200
    assert answer(client, pid, sid).status_code == 200
    assert len(model.calls) == 2
    assert len(app.state.store.list(pid, "message")) == 2


def test_document_change_during_retrieval_cannot_produce_a_snapshot(workspace, monkeypatch):
    client, app, pid, doc, model = workspace

    retrieve = app.state.text_retrieval.retrieve

    async def changing_retrieve(*args, **kwargs):
        results = await retrieve(*args, **kwargs)
        app.state.store.update(pid, "document", doc["id"], {"title": "Changed while searching"})
        return results

    monkeypatch.setattr(app.state.text_retrieval, "retrieve", changing_retrieve)
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "information"})
    assert response.status_code == 409, response.text
    assert app.state.store.list(pid, "retrieval_snapshot") == []


@pytest.mark.parametrize("question,results", [("", ["placeholder"]), ("question", [])])
def test_no_question_or_no_evidence_does_not_invoke_model(workspace, question, results):
    client, app, pid, doc, model = workspace
    snapshot = create_snapshot(
        app.state.store, pid, question, results, {}, corpus_revision(app.state.store, pid)
    )
    assert answer(client, pid, snapshot["id"]).status_code == 422
    assert not model.calls


def test_missing_model_configuration_retains_snapshot_for_retry(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    app.state.settings.model_name = ""
    assert answer(client, pid, sid).status_code == 503
    assert not model.calls
    app.state.settings.model_name = "fixture"
    assert answer(client, pid, sid).status_code == 200


def test_backup_keeps_answer_provenance_but_omits_temporary_snapshot_state(workspace):
    client, app, pid, doc, model = workspace
    sid = retrieve(client, pid)["snapshot_id"]
    assert answer(client, pid, sid).status_code == 200
    backup = client.get(f"/api/projects/{pid}/export").json()
    assert "retrieval_snapshots" not in backup
    assert "lease" not in str(backup)
    assert "fixture-only" not in str(backup)
    assert backup["messages"][-1]["snapshot_id"] == sid
    assert backup["messages"][-1]["used_sources"][0]["text"] == TEXT


@pytest.mark.parametrize("vision", [True, False])
def test_saved_pdf_candidates_bind_real_page_or_text_without_retrieval(workspace, monkeypatch, vision):
    client, app, pid, doc, model = workspace
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(300, 300), invariant=1)
    canvas.drawString(10, 200, "This page contains original evidence.")
    canvas.showPage()
    canvas.save()
    uploaded = client.post(
        f"/api/projects/{pid}/documents/upload",
        files={
            "file": ("paper.pdf", buffer.getvalue(), "application/pdf"),
        },
    ).json()
    sid = create_snapshot(
        app.state.store,
        pid,
        "What is on the page?",
        [
            {
                "id": f"{uploaded['id']}:p1",
                "kind": "page",
                "document_id": uploaded["id"],
                "page_number": 1,
            }
        ],
        {},
        corpus_revision(app.state.store, pid),
    )["id"]
    if vision:
        app.state.settings.model_base_url = "https://api.deepseek.com/v1"
        app.state.settings.model_name = "deepseek-flash"

    async def forbidden(*args, **kwargs):
        pytest.fail("PDF answer attempted to retrieve")

    monkeypatch.setattr(app.state.text_retrieval, "retrieve", forbidden)
    response = answer(client, pid, sid)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["used_sources"][0]["document_id"] == uploaded["id"]
    assert data["used_sources"][0]["page_number"] == 1
    assert data["answer_trace"]["image_count"] == int(vision)
    if vision:
        assert model.calls[0][1]["images"][0][1].startswith(b"\x89PNG")
        assert data["visual_references"][0]["document_id"] == uploaded["id"]
    else:
        assert data["used_sources"][0]["kind"] == "page_text"
        assert not model.calls[0][1].get("images")
        assert data["citations"][0]["document_id"] == uploaded["id"]


@pytest.mark.parametrize(
    "vision, page_count, blank_page",
    [
        (True, 6, None),
        (False, 6, None),
        (True, 10, 5),
        (False, 10, 5),
    ],
)
def test_pdf_evidence_keeps_ranked_pages_up_to_the_total_limit(workspace, vision, page_count, blank_page):
    client, app, pid, _, model = workspace
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(300, 300), invariant=1)
    for page in range(1, page_count + 1):
        if page != blank_page:
            canvas.drawString(10, 200, f"Original evidence from page {page}.")
        canvas.showPage()
    canvas.save()
    uploaded = client.post(
        f"/api/projects/{pid}/documents/upload",
        files={"file": ("paper.pdf", buffer.getvalue(), "application/pdf")},
    )
    assert uploaded.status_code == 201, uploaded.text
    doc_id = uploaded.json()["id"]
    ranked_pages = list(range(page_count, 0, -1))
    expected_pages = [page for page in ranked_pages if vision or page != blank_page][:8]
    sid = create_snapshot(
        app.state.store,
        pid,
        "What evidence is in the paper?",
        [{"id": f"{doc_id}:p{page}", "kind": "page"} for page in ranked_pages],
        {},
        corpus_revision(app.state.store, pid),
    )["id"]
    if vision:
        app.state.settings.model_base_url = "https://api.deepseek.com/v1"
        app.state.settings.model_name = "deepseek-flash"

    response = answer(client, pid, sid)
    assert response.status_code == 200, response.text
    payload, kwargs = model.calls[0]
    sources = payload["sources"]
    assert [source["page_number"] for source in sources] == expected_pages
    expected_ids = [f"P{i}" for i in range(1, len(expected_pages) + 1)]
    assert [source["source_id"] for source in sources] == expected_ids
    assert [source["text"].strip() for source in sources] == [
        "" if page == blank_page else f"Original evidence from page {page}." for page in expected_pages
    ]
    image_ids = [source_id for source_id, _ in kwargs.get("images", [])]
    assert image_ids == (expected_ids if vision else [])
    assert [source["source_id"] for source in sources if source["kind"] == "page_image"] == image_ids
    assert response.json()["used_sources"] == sources


def test_three_page_excerpts_reach_reranking_and_the_saved_answer(workspace, monkeypatch):
    client, app, pid, _, model = workspace
    passages = [
        "Figure caption: relevant information is measured in long contexts.",
        "Body: context position affects how relevant information is used.",
        "Method: we measured information retrieval in each prompt context.",
        "Appendix note: context information is available in all trials.",
    ]
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(500, 300), invariant=1)
    for index, passage in enumerate(passages):
        canvas.drawString(10, 270 - index * 40, f"{index + 1} Evidence Group")
        canvas.drawString(10, 250 - index * 40, passage)
    canvas.showPage()
    canvas.save()
    upload = client.post(
        f"/api/projects/{pid}/documents/upload",
        files={"file": ("paper.pdf", buffer.getvalue(), "application/pdf")},
    )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["id"]
    stored = {
        chunk["text"]: chunk
        for chunk in app.state.store.list(pid, "chunk")
        if chunk["document_id"] == document_id
    }

    async def ordered_chunks(*args, **kwargs):
        return [stored[passage] for passage in passages]

    class Reranker:
        identity = "fixture-reranker"

        def predict(self, query, documents):
            assert len(documents) == 1 and "image" in documents[0]
            text = documents[0]["text"]
            assert all(passage in text for passage in passages[:3])
            assert passages[3] not in text
            return [1.0]

    monkeypatch.setattr(app.state.text_retrieval, "retrieve", ordered_chunks)
    app.state.multimodal_reranker = Reranker()
    batch = retrieve(client, pid)
    (page,) = batch["results"]
    assert page["ranks"] == {"text": 1}
    assert [item["quote"] for item in page["text_evidence"]] == passages[:3]
    assert batch["trace"]["multimodal_rerank"]["status"] == "completed"

    async def forbidden(*args, **kwargs):
        pytest.fail("Answering should reuse the saved candidate")

    monkeypatch.setattr(app.state.text_retrieval, "retrieve", forbidden)
    response = answer(client, pid, batch["snapshot_id"])
    assert response.status_code == 200, response.text
    (used_page,) = response.json()["used_sources"]
    assert used_page["source_id"] == "P1"
    assert used_page["text_evidence"] == page["text_evidence"]
    for payload, _ in model.calls:
        assert payload["sources"][0]["text_evidence"] == page["text_evidence"]


def test_conversations_scope_snapshots_and_restore_only_current_evidence(workspace):
    client, app, pid, _, model = workspace
    base = f"/api/projects/{pid}"
    first, second = [client.post(f"{base}/conversations").json()["id"] for _ in range(2)]
    other = client.post("/api/projects", json={"title": "其他课题", "question": "资料"}).json()["id"]
    for path, body in [
        ("retrieve/unified", {"query": "context"}),
        ("chat", {"message": "context"}),
    ]:
        response = client.post(f"/api/projects/{other}/{path}", json={**body, "conversation_id": first})
        assert response.status_code == 404
    assert client.get(f"/api/projects/{other}/conversations/{first}/retrieval").status_code == 404
    assert not model.calls

    def search(cid, question):
        response = client.post(f"{base}/retrieve/unified", json={"conversation_id": cid, "query": question})
        assert response.status_code == 200, response.text
        return response.json()["snapshot_id"]

    sid = search(first, "context information")
    next_sid = search(second, "information")
    with TestClient(create_app(app.state.settings, model)) as restarted:
        pending = restarted.get(f"{base}/conversations/{first}/retrieval").json()
        assert pending["snapshot_id"] == sid and pending["question"] == "context information"
    assert answer(client, pid, sid).status_code == 200
    assert client.get(f"{base}/conversations/{first}/retrieval").json() is None
    assert answer(client, pid, next_sid).status_code == 200
    assert model.calls[2][0]["history"] == []
    sid = search(first, "beginning context")
    assert answer(client, pid, sid).status_code == 200
    assert answer(client, pid, sid).status_code == 200
    assert [m["content"] for m in model.calls[4][0]["history"] if m["role"] == "user"] == [
        "context information"
    ]
    backup = client.get(f"{base}/export").json()
    assert [m["conversation_id"] for m in backup["messages"]] == [first, first, second, second, first, first]
    assert [c["title"] for c in backup["conversations"]] == ["context information", "information"]
    assert all("pending_snapshot_id" not in c for c in backup["conversations"])

    search(first, "new context")
    client.post(f"{base}/documents", json={"title": "补充资料", "content": "other context"})
    assert client.get(f"{base}/conversations/{first}/retrieval").json() == {
        "question": "new context",
        "stale": True,
    }
