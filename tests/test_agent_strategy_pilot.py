import json
import sys
from types import SimpleNamespace

import pytest

from scripts import agent_strategy_pilot as pilot


def test_pilot_freezes_conditions_and_keeps_runs_separate(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    source = dataset / "corpus.jsonl"
    source.write_text(
        json.dumps({"document_id": pilot.PAPER, "title": "公开论文", "text": "固定片段"}) + "\n",
        encoding="utf-8",
    )
    (dataset / "queries.jsonl").write_text(
        "".join(json.dumps({"query_id": qid, "query": text}) + "\n" for qid, text in pilot.QUESTIONS),
        encoding="utf-8",
    )
    monkeypatch.setattr(pilot, "SOURCE", source)
    monkeypatch.setattr(
        pilot,
        "Settings",
        lambda **kwargs: SimpleNamespace(
            model_configured=True,
            model_name="fixture",
            model_max_tokens=kwargs.get("model_max_tokens", 100),
            model_json_mode=True,
        ),
    )
    calls = []

    def fake_run(title, content, question, strategy, max_model_calls, max_output_tokens):
        calls.append((title, content, question, strategy, max_model_calls, max_output_tokens))
        return {
            "status": "completed",
            "actual_model_calls": 4,
            "provider_reported_tokens": None,
            "followup_decisions": [],
        }

    monkeypatch.setattr(pilot, "run_once", fake_run)
    target = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["pilot", "--output", str(target)])
    pilot.main()
    protocol = json.loads((target / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["repetitions_per_condition"] == 1
    assert protocol["allow_web"] is False
    assert len(calls) == 6
    assert all(c[0:2] == ("公开论文", "固定片段") for c in calls)
    assert len(list(target.glob("q*.json"))) == 6
    assert (
        json.loads((target / "q1-never.json").read_text(encoding="utf-8"))["question_id"]
        == pilot.QUESTIONS[0][0]
    )
    with pytest.raises(FileExistsError):
        pilot.main()
    monkeypatch.setattr(sys, "argv", ["pilot", "--output", str(target), "--resume"])
    pilot.main()
    assert len(calls) == 6
    protocol["notes"][-1] = "两个问题来自同一篇论文，每种条件运行一次，不能用于推断总体优劣。"
    (target / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
    pilot.main()
    assert len(calls) == 6
    selected_target = tmp_path / "selected"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pilot",
            "--output",
            str(selected_target),
            "--question-index",
            "2",
            "--max-model-calls",
            "8",
            "--max-output-tokens",
            "1000",
        ],
    )
    pilot.main()
    selected = json.loads((selected_target / "protocol.json").read_text(encoding="utf-8"))
    assert selected["questions"] == [{"id": pilot.QUESTIONS[1][0], "text": pilot.QUESTIONS[1][1]}]
    assert selected["max_model_calls_per_run"] == 8
    assert selected["max_output_tokens"] == 1000
    assert len(calls) == 9
    assert all(call[-2:] == (8, 1000) for call in calls[6:])
