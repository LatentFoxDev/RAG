"""Decision traces and bounded, gap-driven follow-up with no external APIs."""

import hashlib
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.db import Store as SqliteStore
from research_agent.workflow import ResearchEngine, WorkflowError, new_run


class Store:
    def __init__(self):
        self.run = {
            "question": "original question",
            "max_model_calls": 10,
            "model_calls": 3,
            "events": [],
        }

    def get(self, project_id, kind, record_id):
        return deepcopy(self.run)

    def event(self, project_id, run_id, stage, message, **fields):
        self.run["events"].append({"stage": stage, "message": message})
        self.run.update(fields)
        return deepcopy(self.run)


@pytest.fixture
def engine():
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    return ResearchEngine(Store(), None, settings)


def state():
    return {
        "project_id": "p",
        "run_id": "r",
        "rounds": 1,
        "plan": {"queries": ["first search"], "questions": ["first question"]},
        "retrieval_queries": ["original question", "first search", "first question"],
        "analysis": {"gaps": ["缺少具体实验成本"], "follow_up_query": "experiment cost"},
    }


def test_decision_records_gap_budget_and_is_idempotent_across_routing_replay(engine):
    s = state()
    assert engine.after_analysis(s) == "gather"
    decision = engine.store.run["followup_decisions"][0]
    assert decision["reason"] == "evidence_gap"
    assert decision["action"] == "gather"
    assert decision["gap_count"] == 1
    assert decision["remaining_model_calls"] == 7
    assert engine.after_analysis(s) == "gather"
    assert len(engine.store.run["followup_decisions"]) == 1
    assert len(engine.store.run["events"]) == 1
    assert "缺少具体实验成本" not in str(engine.store.run["events"])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"gaps": []}, "no_gap"),
        ({"gaps": ["   "]}, "no_gap"),
        ({"gaps": None}, "no_gap"),
        ({"follow_up_query": ""}, "invalid_query"),
        ({"follow_up_query": " ？？？ "}, "invalid_query"),
        ({"follow_up_query": " ＦＩＲＳＴ   ＳＥＡＲＣＨ "}, "duplicate_query"),
    ],
)
def test_invalid_or_duplicate_followup_stops_and_explains(engine, change, expected):
    s = state()
    s["analysis"].update(change)
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] == expected
    assert engine.store.run["events"][-1]["stage"] == "analyzing"


def test_budget_and_round_limits_stop_before_expensive_calls(engine):
    s = state()
    engine.store.run["model_calls"] = 6
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] == "insufficient_budget"
    engine.store.run["model_calls"] = 3
    s["rounds"] = 2
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] == "round_limit"


def test_older_checkpoints_without_gap_or_query_history_still_resume(engine):
    s = state()
    del s["analysis"]["gaps"]
    del s["retrieval_queries"]
    assert engine.after_analysis(s) == "gather"
    assert engine.store.run["followup_decisions"][-1]["reason"] == "legacy_followup"
    assert "旧任务" in engine.store.run["events"][-1]["message"]
    s["analysis"]["follow_up_query"] = "  FIRST SEARCH "
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] == "duplicate_query"


def test_decision_survives_store_restart_without_duplicate_events(tmp_path):
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    database = tmp_path / "isolated.sqlite"
    store = SqliteStore(database)
    project = store.create_project("科研", "original question")
    run = store.put(
        project["id"], "run", {"question": "original question", "max_model_calls": 10, "model_calls": 3}
    )
    s = {**state(), "project_id": project["id"], "run_id": run["id"]}
    assert ResearchEngine(store, None, settings).after_analysis(s) == "gather"
    restored = SqliteStore(database)
    assert ResearchEngine(restored, None, settings).after_analysis(s) == "gather"
    saved = restored.get(project["id"], "run", run["id"])
    assert len(saved["followup_decisions"]) == len(saved["events"]) == 1
    assert saved["followup_decisions"][0]["reason"] == "evidence_gap"


def test_pre_strategy_decision_replay_deduplicates_without_suppressing_new_strategy(tmp_path):
    """Simulate the actual old signature persisted before the strategy upgrade."""
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    database = tmp_path / "isolated.sqlite"
    store = SqliteStore(database)
    project = store.create_project("科研", "original question")
    pid = project["id"]
    run = store.put(pid, "run", {"question": "original question", "max_model_calls": 10, "model_calls": 3})
    rid = run["id"]
    # Build explicitly to avoid ambiguity between separators and digits.
    old_signature = hashlib.sha256(
        "\0".join(["1", "experiment cost", "evidence_gap", "7", "1"]).encode()
    ).hexdigest()
    old_decision = {
        "id": old_signature,
        "round": 1,
        "action": "gather",
        "reason": "evidence_gap",
        "gap_count": 1,
        "remaining_model_calls": 7,
    }
    store.event(pid, rid, "analyzing", "升级前已有决策。", followup_decisions=[old_decision])
    s = {**state(), "project_id": pid, "run_id": rid}
    restarted = SqliteStore(database)
    engine = ResearchEngine(restarted, None, settings)
    assert engine.after_analysis(s) == "gather"
    saved = restarted.get(pid, "run", rid)
    assert saved["followup_decisions"] == [old_decision]
    assert len(saved["events"]) == 1

    # Same input but a newly selected policy must create its own trace.
    restarted.update(pid, "run", rid, {"followup_strategy": "query_driven"})
    assert engine.after_analysis(s) == "gather"
    saved = restarted.get(pid, "run", rid)
    assert len(saved["events"]) == 2
    assert [item.get("strategy") for item in saved["followup_decisions"]] == [None, "query_driven"]
    assert saved["followup_decisions"][-1]["reason"] == "suggested_query"


def test_old_signature_does_not_hide_new_strategy_with_same_stop_reason(tmp_path):
    settings = SimpleNamespace(embedding_base_url="", embedding_model="", max_concurrent_runs=1)
    store = SqliteStore(tmp_path / "isolated.sqlite")
    pid = store.create_project("科研", "original question")["id"]
    rid = store.put(pid, "run", {"question": "original question", "max_model_calls": 10, "model_calls": 3})[
        "id"
    ]
    s = {**state(), "project_id": pid, "run_id": rid}
    s["analysis"]["follow_up_query"] = "first search"
    old_id = hashlib.sha256(
        "\0".join(["1", "first search", "duplicate_query", "7", "1"]).encode()
    ).hexdigest()
    store.event(pid, rid, "analyzing", "旧策略已经拒绝重复查询。", followup_decisions=[{"id": old_id}])
    store.update(pid, "run", rid, {"followup_strategy": "query_driven"})
    engine = ResearchEngine(SqliteStore(store.path), None, settings)
    assert engine.after_analysis(s) == "verify"
    saved = engine.store.get(pid, "run", rid)
    assert len(saved["events"]) == 2
    assert saved["followup_decisions"][-1]["strategy"] == "query_driven"
    assert saved["followup_decisions"][-1]["reason"] == "duplicate_query"


def test_never_strategy_does_not_follow_even_with_gap_and_new_query(engine):
    engine.store.run["followup_strategy"] = "never"
    assert engine.after_analysis(state()) == "verify"
    decision = engine.store.run["followup_decisions"][-1]
    assert decision["strategy"] == "never"
    assert decision["reason"] == "policy_never"


def test_query_driven_can_follow_suggested_query_without_gap(engine):
    engine.store.run["followup_strategy"] = "query_driven"
    s = state()
    s["analysis"]["gaps"] = []
    assert engine.after_analysis(s) == "gather"
    decision = engine.store.run["followup_decisions"][-1]
    assert decision["strategy"] == "query_driven"
    assert decision["reason"] == "suggested_query"
    s["rounds"] = 2
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] == "round_limit"


@pytest.mark.parametrize("case", ["duplicate", "budget", "invalid"])
def test_query_driven_still_obeys_safety_limits(engine, case):
    engine.store.run["followup_strategy"] = "query_driven"
    s = state()
    if case == "duplicate":
        s["analysis"]["follow_up_query"] = "first search"
    elif case == "budget":
        engine.store.run["model_calls"] = 6
    else:
        s["analysis"]["follow_up_query"] = "!？！"
    assert engine.after_analysis(s) == "verify"
    assert engine.store.run["followup_decisions"][-1]["reason"] in {
        "duplicate_query",
        "insufficient_budget",
        "invalid_query",
    }


def test_unknown_stored_strategy_fails_closed(engine):
    engine.store.run["followup_strategy"] = "other"
    with pytest.raises(WorkflowError, match="补检策略无效"):
        engine.after_analysis(state())
    assert engine.store.run["events"] == []


def test_api_validates_and_persists_strategy_and_defaults_for_old_callers(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "isolated",
        model_name="fake",
        model_api_key=SecretStr("dummy"),
        api_token=SecretStr(""),
    )
    app = create_app(settings)
    app.state.engine.launch = lambda *_: None
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"title": "任务", "question": "研究问题"}).json()["id"]
        client.post(
            f"/api/projects/{pid}/documents", json={"title": "材料", "content": "提供足够长的原文用于检索。"}
        ).raise_for_status()
        route = f"/api/projects/{pid}/runs"
        default = client.post(route, json={"question": "问题"})
        assert default.status_code == 202
        assert default.json()["followup_strategy"] == "gap_driven"
        selected = client.post(route, json={"question": "问题", "followup_strategy": "never"})
        assert selected.status_code == 202
        rid = selected.json()["id"]
        assert client.get(f"{route}/{rid}").json()["followup_strategy"] == "never"
        invalid = client.post(route, json={"question": "问题", "followup_strategy": "unlimited"})
        assert invalid.status_code == 422
        # The internal scheduler invokes new_run without an API schema.
        scheduled = new_run(app.state.store, pid, {"question": "定时任务"})
        assert scheduled["followup_strategy"] == "gap_driven"


@pytest.mark.parametrize(
    ("strategy", "analyses", "reason"),
    [("gap_driven", 1, "no_gap"), ("query_driven", 2, "suggested_query"), ("never", 1, "policy_never")],
)
def test_strategy_comparison_through_full_offline_workflow(tmp_path, strategy, analyses, reason):
    class ScriptedModel:
        def __init__(self):
            self.schemas = []
            self.analysis_prompts = []

        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            if before_call:
                before_call()
            self.schemas.append(schema.__name__)
            if on_usage:
                on_usage(3)
            if schema.__name__ == "PlanOutput":
                result = {"questions": ["BM25 检索效果"], "queries": ["BM25 检索"]}
            elif schema.__name__ == "AnalysisOutput":
                self.analysis_prompts.append(task)
                source = payload["sources"][0]
                result = {
                    "claims": [
                        {
                            "text": "BM25 需要评价检索结果。",
                            "evidence": [
                                {
                                    "chunk_id": source["id"],
                                    "quote": "BM25 ranking 检索结果需要人工判断相关性。",
                                }
                            ],
                        }
                    ],
                    "gaps": [],
                    "follow_up_query": "ranking",
                }
            elif schema.__name__ == "ReviewOutput":
                result = {"verdicts": [{"claim_index": 0, "status": "supported", "reason": "原文直接说明。"}]}
            elif schema.__name__ == "ReportOutput":
                result = {
                    "title": "检索报告",
                    "sections": [{"heading": "结果", "text": "结果需要相关性判断。", "claim_indices": [0]}],
                    "limitations": [],
                    "next_steps": [],
                }
            else:
                raise AssertionError(schema.__name__)
            return schema.model_validate(result)

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "isolated",
        model_name="fake",
        model_api_key=SecretStr("dummy"),
        api_token=SecretStr(""),
        embedding_base_url="",
        embedding_model="",
        ranker_path="",
        cross_encoder_path="",
    )
    model = ScriptedModel()
    with TestClient(create_app(settings, model)) as client:
        pid = client.post("/api/projects", json={"title": "任务", "question": "BM25 检索效果"}).json()["id"]
        client.post(
            f"/api/projects/{pid}/documents",
            json={"title": "材料", "content": "BM25 ranking 检索结果需要人工判断相关性。"},
        ).raise_for_status()
        start = client.post(
            f"/api/projects/{pid}/runs",
            json={"question": "BM25 检索效果", "followup_strategy": strategy, "max_model_calls": 10},
        )
        assert start.status_code == 202
        rid = start.json()["id"]
        for _ in range(200):
            run = client.get(f"/api/projects/{pid}/runs/{rid}").json()
            if run["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert run["status"] == "completed", run.get("error")
        assert run["followup_decisions"][0]["reason"] == reason
        assert run["model_calls"] == 3 + analyses
        assert model.schemas.count("AnalysisOutput") == analyses
        assert len(set(model.analysis_prompts)) == 1
        assert run["report_id"]
