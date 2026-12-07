"""Tests for bounded follow-up retrieval; no external model or user data."""

import asyncio
from types import SimpleNamespace

from research_agent.workflow import ResearchEngine


def chunk(number):
    return {"id": str(number), "document_id": "paper", "text": f"evidence {number}", "locator": "p.1"}


class FakeStore:
    def __init__(self):
        self.run = {
            "status": "running",
            "question": "Original query",
            "max_sources": 4,
            "max_model_calls": 10,
            "model_calls": 2,
            "allow_web": False,
        }

    def get(self, project_id, kind, record_id):
        return self.run

    def has_chunks(self, project_id):
        return bool(self.list(project_id, "chunk"))

    def list(self, project_id, kind):
        return [chunk(0)] if kind == "chunk" else []


def make_engine():
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    engine = ResearchEngine(FakeStore(), None, settings)
    events = []
    engine.event = lambda state, stage, message, **kw: events.append((stage, message, kw))
    return engine, events


def base_state():
    return {
        "project_id": "p",
        "run_id": "r",
        "rounds": 1,
        "plan": {"queries": ["first search"], "questions": ["first question"]},
        "analysis": {"follow_up_query": "missing cost"},
        "retrieval_queries": ["Original query", "first search", "first question"],
        "chunks": [chunk(i) for i in range(20)],
    }


def test_followup_reserves_room_and_preserves_previous_evidence():
    engine, events = make_engine()
    calls = []

    async def retrieve(project_id, query, limit):
        calls.append(query)
        return [chunk(i) for i in range(20, 25)]

    engine.retrieve = retrieve
    state = base_state()
    assert engine.after_analysis(state) == "gather"
    result = asyncio.run(engine.gather(state))
    ids = [item["id"] for item in result["chunks"]]
    assert calls == ["missing cost"]
    assert ids == [str(i) for i in range(15)] + [str(i) for i in range(20, 25)]
    assert result["retrieval_queries"][-1] == "missing cost"
    assert events[-1][2]["new_evidence_count"] == 5


def test_followup_no_new_results_retains_all_prior_chunks():
    engine, events = make_engine()

    async def retrieve(project_id, query, limit):
        return []

    engine.retrieve = retrieve
    result = asyncio.run(engine.gather(base_state()))
    assert [c["id"] for c in result["chunks"]] == [str(i) for i in range(20)]
    assert events[-1][2]["new_evidence_count"] == 0


def test_duplicate_query_and_budget_stop_retrieval_including_old_checkpoint():
    engine, _ = make_engine()
    state = base_state()
    state["analysis"]["follow_up_query"] = "  ＦＩＲＳＴ   ＳＥＡＲＣＨ "
    assert engine.after_analysis(state) == "verify"
    del state["retrieval_queries"]  # Checkpoints written by previous versions remain usable.
    assert engine.after_analysis(state) == "verify"
    state["analysis"]["follow_up_query"] = "new evidence"
    engine.store.run["model_calls"] = 6
    assert engine.after_analysis(state) == "verify"


def test_followup_replaces_a_source_when_document_limit_is_full():
    engine, events = make_engine()
    engine.store.run["max_sources"] = 3
    state = base_state()
    for index, item in enumerate(state["chunks"]):
        item["document_id"] = f"paper-{index % 3}"

    async def retrieve(project_id, query, limit):
        return [{**chunk(i), "document_id": "new-paper"} for i in range(20, 25)]

    engine.retrieve = retrieve
    result = asyncio.run(engine.gather(state))
    assert len({item["document_id"] for item in result["chunks"]}) == 3
    assert {item["id"] for item in result["chunks"]}.issuperset({str(i) for i in range(20, 25)})
    assert any(item["document_id"] != "new-paper" for item in result["chunks"])
    assert "替换部分旧来源" in events[-1][1]
