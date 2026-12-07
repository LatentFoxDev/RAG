import asyncio
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.db import Store
from research_agent.workflow import ResearchEngine


def make_chunk(number):
    return {"id": str(number), "document_id": "paper", "text": f"source text {number}", "locator": "p1"}


def test_seen_history_prevents_rediscovered_evicted_chunk_counting_as_new():
    class FakeStore:
        def get(self, *_):
            return {
                "status": "running",
                "question": "q",
                "max_sources": 2,
                "allow_web": False,
                "max_followups": 3,
            }

        def has_chunks(self, project_id):
            return bool(self.list(project_id, "chunk"))

        def list(self, *_):
            return [make_chunk(0)]

    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    engine = ResearchEngine(FakeStore(), None, settings)
    engine.event = lambda *args, **kwargs: None

    async def retrieve(*args, **kwargs):
        return [make_chunk(1)]

    engine.retrieve = retrieve
    state = {
        "project_id": "p",
        "run_id": "r",
        "rounds": 2,
        "chunks": [make_chunk(0)],
        "seen_chunk_ids": ["0", "1"],
        "plan": {"queries": [], "questions": []},
        "analysis": {"follow_up_query": "new query"},
        "retrieval_queries": [],
    }
    result = asyncio.run(engine.gather(state))
    assert result["last_followup_new_count"] == 0
    assert result["seen_chunk_ids"] == ["0", "1"]
    assert [item["id"] for item in result["chunks"]] == ["0"]


def test_no_new_decision_replay_is_idempotent_and_legacy_keeps_old_route(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    pid = store.create_project("项目", "问题")["id"]
    rid = store.put(
        pid,
        "run",
        {"question": "问题", "max_model_calls": 10, "model_calls": 2, "max_followups": 3},
    )["id"]
    state = {
        "project_id": pid,
        "run_id": rid,
        "rounds": 2,
        "last_followup_new_count": 0,
        "analysis": {"gaps": ["缺口"]},
    }
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    assert ResearchEngine(store, None, settings).after_gather(state) == "verify"
    restarted = Store(store.path)
    assert ResearchEngine(restarted, None, settings).after_gather(state) == "verify"
    saved = restarted.get(pid, "run", rid)
    assert len(saved["events"]) == 1
    assert saved["followup_decisions"][0]["reason"] == "no_new_evidence"
    assert saved["followup_decisions"][0]["new_evidence_count"] == 0
    restarted.update(pid, "run", rid, {"max_followups": 1})
    assert ResearchEngine(restarted, None, settings).after_gather(state) == "analyze"


@pytest.mark.parametrize("novel", [True, False])
def test_full_sqlite_graph_multi_round_and_no_new_early_stop(tmp_path, novel):
    class ScriptedModel:
        def __init__(self):
            self.analysis_count = 0

        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if before_call:
                before_call()
            if on_usage:
                on_usage(1)
            if schema.__name__ == "PlanOutput":
                result = {"questions": ["检索问题"], "queries": ["first"]}
            elif schema.__name__ == "AnalysisOutput":
                self.analysis_count += 1
                source = payload["sources"][0]
                result = {
                    "claims": [
                        {
                            "text": "证据需要核验",
                            "evidence": [{"chunk_id": source["id"], "quote": source["text"][:40]}],
                        }
                    ],
                    "gaps": ["仍需证据"],
                    "follow_up_query": f"extra-{self.analysis_count}",
                }
            elif schema.__name__ == "ReviewOutput":
                result = {"verdicts": [{"claim_index": 0, "status": "supported", "reason": "原文支持"}]}
            elif schema.__name__ == "ReportOutput":
                result = {
                    "title": "报告",
                    "sections": [{"heading": "结果", "text": "证据需要核验", "claim_indices": [0]}],
                    "limitations": [],
                    "next_steps": [],
                }
            else:
                raise AssertionError(schema.__name__)
            return schema.model_validate(result)

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        model_name="fake",
        model_api_key=SecretStr("dummy"),
        api_token=SecretStr(""),
        embedding_base_url="",
        embedding_model="",
        ranker_path="",
        cross_encoder_path="",
    )
    model = ScriptedModel()
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"title": "任务", "question": "检索问题"}).json()["id"]
        for n in range(4):
            client.post(
                f"/api/projects/{pid}/documents",
                json={"title": f"材料{n}", "content": f"第 {n} 篇材料说明科学证据需要独立核验与检查。"},
            ).raise_for_status()
        chunks = app.state.store.list(pid, "chunk")

        async def retrieve(project_id, query, limit):
            index = int(query.split("-")[1]) if query.startswith("extra-") else 0
            return [deepcopy(chunks[index if novel else 0])]

        app.state.engine.retrieve = retrieve
        route = f"/api/projects/{pid}/runs"
        start = client.post(route, json={"question": "检索问题", "max_followups": 3, "max_model_calls": 12})
        assert start.status_code == 202
        assert start.json()["max_followups"] == 3
        rid = start.json()["id"]
        for _ in range(250):
            run = client.get(f"{route}/{rid}").json()
            if run["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert run["status"] == "completed", run.get("error")
        assert model.analysis_count == (4 if novel else 1)
        assert run["followup_decisions"][-1]["reason"] == ("round_limit" if novel else "no_new_evidence")
        assert run["model_calls"] == (7 if novel else 4)
        assert client.post(route, json={"question": "问题", "max_followups": 4}).status_code == 422

        async def read_checkpoint():
            # The report can be published before LangGraph saves its final checkpoint.
            task = app.state.engine.tasks.get(rid)
            if task is not None:
                await asyncio.wait_for(asyncio.shield(task), timeout=5)
            async with AsyncSqliteSaver.from_conn_string(
                str(settings.data_dir / "checkpoints.sqlite")
            ) as saver:
                graph = app.state.engine.graph(saver)
                snapshot = await graph.aget_state({"configurable": {"thread_id": rid}})
                return snapshot.values

        restored = client.portal.call(read_checkpoint)
        assert restored["rounds"] == (4 if novel else 2)
        assert len(restored["seen_chunk_ids"]) == (4 if novel else 1)
        assert restored["last_followup_new_count"] == (1 if novel else 0)
