import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from research_agent.db import Store
from research_agent.workflow import ResearchEngine


def setup_case(tmp_path, *, claims=1):
    path = tmp_path / "workspace.sqlite"
    first = Store(path)
    second = Store(path)
    pid = first.create_project("课题", "问题")["id"]
    run = first.put(pid, "run", {"status": "running", "question": "问题", "mode": "research"})
    rid = run["id"]
    document = first.put(pid, "document", {"title": "文献", "kind": "text", "url": ""})
    chunk = {
        "id": "c1",
        "document_id": document["id"],
        "text": "论文原文包含需要核验的重要证据。",
        "locator": "位置",
    }
    originals = []
    for i in range(claims):
        originals.append(
            first.put(
                pid,
                "claim",
                {
                    "run_id": rid,
                    "text": f"结论{i}",
                    "status": "supported",
                    "reason": "模型判断",
                    "evidence": [],
                    "reviewed_by": "model",
                },
                f"{rid}-claim-{i}",
            )
        )
    state = {
        "project_id": pid,
        "run_id": rid,
        "chunks": [chunk],
        "claims": originals,
        "draft_claims": originals,
        "analysis": {
            "gaps": [],
            "claims": [
                {"text": f"结论{i}", "evidence": [{"chunk_id": "c1", "quote": chunk["text"]}]}
                for i in range(claims)
            ],
        },
        "draft": {
            "title": "报告",
            "sections": [{"heading": "结果", "text": "结论", "claim_indices": [0]}],
            "limitations": [],
            "next_steps": [],
        },
    }
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    engine = ResearchEngine(first, None, settings)
    engine.gate = lambda _: None
    engine.event = lambda *args, **kwargs: None

    async def ask(*args, **kwargs):
        return {
            "verdicts": [
                {"claim_index": i, "status": "supported", "reason": "模型支持"} for i in range(claims)
            ]
        }

    engine.ask = ask
    return engine, second, state


def watch_begin(store, event):
    original = store.connect

    class Proxy:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, statement, *args):
            if statement == "BEGIN IMMEDIATE":
                event.set()
            return self.conn.execute(statement, *args)

        def __getattr__(self, key):
            return getattr(self.conn, key)

    @contextmanager
    def wrapped():
        with original() as conn:
            yield Proxy(conn)

    store.connect = wrapped


@pytest.mark.parametrize("stage", ["verify", "finish"])
def test_other_store_human_commit_wins_before_model_write(tmp_path, stage):
    engine, reviewer, state = setup_case(tmp_path)
    pid, cid = state["project_id"], state["claims"][0]["id"]
    attempted = threading.Event()
    watch_begin(engine.store, attempted)
    errors = []

    def run_stage():
        try:
            asyncio.run(getattr(engine, stage)(state))
        except BaseException as exc:
            errors.append(exc)

    with reviewer.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        claim = reviewer.get_in_transaction(conn, pid, "claim", cid)
        claim.update(status="partial", reason="人工审阅：条件不足", reviewed_by="human")
        reviewer.put_many_in_transaction(conn, pid, [("claim", claim, cid)])
        thread = threading.Thread(target=run_stage)
        thread.start()
        assert attempted.wait(5), "model stage did not attempt its transaction"
    thread.join(10)
    assert not thread.is_alive() and not errors
    saved = reviewer.get(pid, "claim", cid)
    assert saved["reviewed_by"] == "human" and saved["reason"] == "人工审阅：条件不足"
    if stage == "finish":
        report = reviewer.get(pid, "report", state["run_id"] + "-report")
        assert report["metadata"]["review_state"] == "evidence_changed"
        assert "人工审阅：条件不足" in report["body"]


@pytest.mark.parametrize("stage", ["verify", "finish"])
def test_failure_midway_rolls_back_all_stage_writes(tmp_path, stage):
    engine, observer, state = setup_case(tmp_path, claims=2)
    original = engine.store.put_many_in_transaction
    count = 0

    def fail_second(conn, project_id, items):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected failure")
        return original(conn, project_id, items)

    engine.store.put_many_in_transaction = fail_second
    with pytest.raises(RuntimeError, match="injected failure"):
        asyncio.run(getattr(engine, stage)(state))
    if stage == "verify":
        assert observer.get(state["project_id"], "claim", state["claims"][0]["id"]) == state["claims"][0]
    else:
        assert observer.list(state["project_id"], "report") == []
        assert observer.list(state["project_id"], "memory") == []
