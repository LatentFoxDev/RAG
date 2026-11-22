import copy
import json
import os
import subprocess
import sys

import pytest

from research_agent.learning.agent_compare import compare_agents


def human(fid, state):
    return {"fact_id": fid, "status": state, "judge_type": "human", "annotator": "reviewer-1"}


def input_fixture():
    conditions = {
        "corpus_sha256": "a" * 64,
        "base_prompt_id": "experiment-v1",
        "max_model_calls": 6,
        "model": {"provider": "fixture", "name": "fake-model", "temperature": 0, "max_output_tokens": 500},
        "retrieval": {
            "mode": "rrf",
            "embedding_model": "fixture-vector",
            "candidate_limit": 10,
            "rrf_k": 60,
            "rerank_model": "",
            "allow_web": False,
        },
    }
    questions = [
        {
            "query_id": "q1",
            "question": "问题一？",
            "facts": [
                {"fact_id": "a", "description": "事实一"},
                {"fact_id": "b", "description": "事实二"},
                {"fact_id": "c", "description": "事实三"},
            ],
        },
        {
            "query_id": "q2",
            "question": "问题二？",
            "facts": [{"fact_id": "d", "description": "事实四"}, {"fact_id": "e", "description": "事实五"}],
        },
    ]

    def run(qid, question, strategy, calls, tokens, judgments):
        return {
            "query_id": qid,
            "question": question,
            "strategy": strategy,
            "conditions": copy.deepcopy(conditions),
            "run_status": "completed",
            "actual_model_calls": calls,
            "reported_tokens": tokens,
            "judgments": judgments,
        }

    runs = [
        run("q1", "问题一？", "baseline", 2, 100, [human("a", "covered"), human("b", "not_covered")]),
        run("q2", "问题二？", "baseline", 4, None, []),
        run("q1", "问题一？", "gap", 6, 200, [human("a", "covered"), human("c", "not_covered")]),
        run("q2", "问题二？", "gap", 3, 0, [human("d", "covered")]),
    ]
    return {"schema_version": 1, "dataset_kind": "toy", "questions": questions, "runs": runs}


def test_human_coverage_unknown_cost_and_paired_intersection():
    result = compare_agents(input_fixture())
    baseline = result["summary"]["baseline"]
    candidate = result["summary"]["gap"]
    assert baseline["mean_actual_model_calls"] == 3
    assert baseline["reported_tokens_known_runs"] == 1
    assert baseline["reported_tokens_unknown_runs"] == 1
    assert baseline["mean_reported_tokens_known_only"] == 100
    assert (baseline["covered_facts"], baseline["judged_facts"], baseline["unknown_facts"]) == (1, 2, 3)
    assert baseline["mean_coverage_among_judged_questions"] == 0.5
    assert result["per_query"][1]["strategies"]["baseline"]["coverage_among_judged"] is None
    assert candidate["mean_actual_model_calls"] == 4.5
    assert candidate["mean_reported_tokens_known_only"] == 100
    assert (candidate["covered_facts"], candidate["judged_facts"], candidate["unknown_facts"]) == (2, 3, 2)
    pair = result["paired"][0]
    assert pair["commonly_judged_facts"] == 1
    assert pair["questions_with_common_judgments"] == 1
    assert pair["difference_candidate_minus_baseline"] == 0
    assert result["dataset_kind"] == "toy"


def test_zero_common_labels_are_not_zero_coverage():
    data = input_fixture()
    for run in data["runs"]:
        run["judgments"] = []
    result = compare_agents(data)
    assert result["paired"][0]["commonly_judged_facts"] == 0
    assert result["paired"][0]["candidate_coverage"] is None
    assert result["paired"][0]["difference_candidate_minus_baseline"] is None
    assert all(s["mean_coverage_among_judged_questions"] is None for s in result["summary"].values())


def test_followup_limit_is_a_visible_strategy_variable_and_old_records_stay_unknown():
    data = input_fixture()
    old = compare_agents(data)
    assert old["strategy_max_followups"] == {"baseline": None, "gap": None}
    assert old["paired"][0]["followup_limit_relation"] == "unknown"
    for run in data["runs"]:
        run["max_followups"] = 0 if run["strategy"] == "baseline" else 3
    result = compare_agents(data)
    assert result["strategy_max_followups"] == {"baseline": 0, "gap": 3}
    assert result["summary"]["gap"]["max_followups"] == 3
    assert result["per_query"][0]["strategies"]["baseline"]["max_followups"] == 0
    assert result["paired"][0]["followup_limit_relation"] == "different"
    assert result["paired"][0]["baseline_max_followups"] == 0
    assert result["paired"][0]["candidate_max_followups"] == 3
    for run in data["runs"]:
        run["max_followups"] = 1
    assert compare_agents(data)["paired"][0]["followup_limit_relation"] == "same"


def test_same_strategy_cannot_mix_known_unknown_or_different_limits():
    for limit1, limit2 in ((None, 1), (0, 1), (3, 1)):
        data = input_fixture()
        data["runs"][0]["max_followups"] = limit1
        data["runs"][1]["max_followups"] = limit2
        with pytest.raises(ValueError, match="补检上限必须一致"):
            compare_agents(data)


@pytest.mark.parametrize("invalid", [-1, 4, True, 1.5, "1"])
def test_followup_limit_rejects_invalid_values(invalid):
    data = input_fixture()
    data["runs"][0]["max_followups"] = invalid
    with pytest.raises(ValueError, match="max_followups"):
        compare_agents(data)


@pytest.mark.parametrize(
    "case",
    [
        "corpus",
        "model",
        "temperature",
        "retrieval",
        "live_web",
        "budget",
        "prompt",
        "question",
        "overbudget",
        "status",
        "duplicate",
        "missing",
        "model_judged",
        "missing_judge",
        "duplicate_fact",
        "wrong_fact",
        "negative_tokens",
        "bool_calls",
        "nan",
        "unknown_annotator",
    ],
)
def test_reject_unfair_or_invalid_records(case):
    data = input_fixture()
    run = data["runs"][0]
    if case == "corpus":
        run["conditions"]["corpus_sha256"] = "b" * 64
    elif case == "model":
        run["conditions"]["model"]["name"] = "other"
    elif case == "temperature":
        run["conditions"]["model"]["temperature"] = 0.5
    elif case == "retrieval":
        run["conditions"]["retrieval"]["candidate_limit"] = 20
    elif case == "live_web":
        for item in data["runs"]:
            item["conditions"]["retrieval"]["allow_web"] = True
    elif case == "budget":
        run["conditions"]["max_model_calls"] = 7
    elif case == "prompt":
        run["conditions"]["base_prompt_id"] = "different"
    elif case == "question":
        run["question"] = "changed"
    elif case == "overbudget":
        run["actual_model_calls"] = 7
    elif case == "status":
        run["run_status"] = "failed"
    elif case == "duplicate":
        data["runs"].append(copy.deepcopy(run))
    elif case == "missing":
        data["runs"].pop()
    elif case == "model_judged":
        run["judgments"][0]["judge_type"] = "model"
    elif case == "missing_judge":
        run["judgments"][0]["annotator"] = ""
    elif case == "duplicate_fact":
        run["judgments"].append(copy.deepcopy(run["judgments"][0]))
    elif case == "wrong_fact":
        run["judgments"][0]["fact_id"] = "absent"
    elif case == "negative_tokens":
        run["reported_tokens"] = -1
    elif case == "bool_calls":
        run["actual_model_calls"] = True
    elif case == "nan":
        run["conditions"]["model"]["temperature"] = float("nan")
    elif case == "unknown_annotator":
        run["judgments"][0].update(status="unknown", judge_type="human")
    with pytest.raises(ValueError):
        compare_agents(data)


def test_cli_input_not_overwritten_and_new_output_does_not_replace_existing(tmp_path):
    source, dest = tmp_path / "input.json", tmp_path / "output.json"
    source.write_text(json.dumps(input_fixture(), ensure_ascii=False), encoding="utf-8")
    before = source.read_bytes()
    command = [
        sys.executable,
        "-m",
        "research_agent.learning.agent_compare",
        str(source),
        "--output",
        str(dest),
    ]
    options = dict(
        capture_output=True, text=True, encoding="utf-8", timeout=30, env={**os.environ, "PYTHONUTF8": "1"}
    )
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr
    report = json.loads(dest.read_text(encoding="utf-8"))
    assert report["summary"]["baseline"]["unknown_facts"] == 3
    assert report["input_sha256"]
    previous = dest.read_bytes()
    result = subprocess.run(command, **options)
    assert result.returncode != 0
    assert dest.read_bytes() == previous and source.read_bytes() == before


def test_cli_rejects_duplicate_json_keys(tmp_path):
    source, dest = tmp_path / "bad.json", tmp_path / "output.json"
    source.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "research_agent.learning.agent_compare", str(source), "--output", str(dest)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode != 0
    assert not dest.exists()
