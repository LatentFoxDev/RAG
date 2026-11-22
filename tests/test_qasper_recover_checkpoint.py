import json

import pytest

from research_agent.learning import qasper_recover_checkpoint as recovery
from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_rerank import fingerprint


def write_evaluation(directory, model, count):
    directory.mkdir()
    protocol = {"partial_debug_only": False, "selected_queries": 3, "total_queries": 3, "model": model}
    (directory / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    (directory / "per-query.jsonl").write_text("{}\n", encoding="utf-8")
    summary = {
        "questions": 3,
        "protocol_sha256": fingerprint(protocol),
        "per_query_sha256": sha256_file(directory / "per-query.jsonl"),
        "paragraph": {
            "eligible": 3,
            "methods": {"ce_top8": {"complete_count": count, "complete_rate": count / 3}},
        },
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_recovery_requires_actual_checkpoint_to_reproduce_logged_score(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"epoch": 2.0, "global_step": 20}), encoding="utf-8"
    )
    identity = {"path": str(checkpoint.resolve()), "files_sha256": {}}
    monkeypatch.setattr(recovery, "model_identity", lambda _: identity)
    baseline, evaluation = tmp_path / "baseline", tmp_path / "evaluation"
    write_evaluation(baseline, {"path": "base"}, 3)
    write_evaluation(evaluation, identity, 2)
    first = {
        "epoch_validation": 1.0,
        "steps": 10,
        "qasper_paragraph_complete_rate": 1 / 3,
        "qasper_paragraph_complete_count": 1,
        "qasper_paragraph_eligible": 3,
    }
    second = {
        "epoch_validation": 2.0,
        "steps": 20,
        "qasper_paragraph_complete_rate": 2 / 3,
        "qasper_paragraph_complete_count": 2,
        "qasper_paragraph_eligible": 3,
    }
    log = tmp_path / "training.log"
    log.write_text(
        "开始 QASPER 微调：hard\n" + json.dumps(first) + "\n" + json.dumps(second), encoding="utf-8"
    )
    result = recovery.verify(log, baseline, evaluation, checkpoint, tmp_path / "audit.json")
    assert result["status"] == "passed"
    assert result["selected_for_use"] == "pretrained"
    second["qasper_paragraph_complete_count"] = 1
    log.write_text(
        "开始 QASPER 微调：hard\n" + json.dumps(first) + "\n" + json.dumps(second), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="没有复现"):
        recovery.verify(log, baseline, evaluation, checkpoint, tmp_path / "invalid.json")
