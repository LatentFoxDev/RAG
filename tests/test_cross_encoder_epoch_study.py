import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from research_agent.learning.cross_encoder_epoch_study import ImprovementTracker, check_baseline
from research_agent.learning.data import Example
from research_agent.learning.epoch_validation import judged_pool_metrics
from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_rerank import fingerprint
from research_agent.learning.verify_epoch_study import verify


def test_baseline_aware_patience_and_ties():
    tracker = ImprovementTracker(0.5, patience=2)
    assert not tracker.update(0.5)
    assert not tracker.update(0.6)
    assert not tracker.update(0.6)
    assert tracker.update(0.59)
    assert tracker.best == 0.6


def test_stop_after_two_epochs_below_baseline():
    tracker = ImprovementTracker(0.7, patience=2)
    assert not tracker.update(0.6)
    assert tracker.update(0.65)
    with pytest.raises(ValueError, match="有限"):
        tracker.update(math.nan)


def test_trec_evaluation_uses_judged_labels_only_after_ranking(monkeypatch):
    pairs_seen = []

    def fake_predict(model, pairs, batch_size):
        pairs_seen.extend(pairs)
        return [0.1, 0.9]

    monkeypatch.setattr("research_agent.learning.epoch_validation.predict_raw", fake_predict)
    rows = [
        Example(query="q", text="negative", label=0, id="n", query_id="one", split="val"),
        Example(query="q", text="positive", label=2, id="p", query_id="one", split="val"),
    ]
    result = judged_pool_metrics(object(), rows, batch_size=2)
    assert result["queries"] == 1
    assert result["ndcg@10"] == 1
    assert result["mrr@10"] == 1
    assert all(len(pair) == 2 and pair[0] == "q" for pair in pairs_seen)


def make_baseline(tmp_path, *, partial=False):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "summary.json").write_text("{}", encoding="utf-8")
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "per-query.jsonl").write_text("{}\n", encoding="utf-8")
    validator = SimpleNamespace(
        partial_debug_only=partial,
        total_queries=1,
        queries=[{"query_id": "q", "eligible_for_primary_summary": True}],
        summary={"dataset_sha256": "dataset"},
        bundle=bundle,
        reference_digest="fixed-reference",
        tokenizer=SimpleNamespace(identity={"tokenizer": "frozen"}),
    )
    identity = {"path": "model", "files_sha256": {"model.safetensors": "model-hash"}}
    protocol = {
        "partial_debug_only": False,
        "total_queries": 1,
        "selected_queries": 1,
        "query_ids_sha256": fingerprint(["q"]),
        "dataset_sha256": "dataset",
        "bundle_summary_sha256": sha256_file(bundle / "summary.json"),
        "fixed_reference_files_sha256": "fixed-reference",
        "tokenizer": validator.tokenizer.identity,
        "model": identity,
        "ce_max_length": 512,
        "batch_size": 2,
        "ce_score": "raw_single_logit_identity_activation",
        "device": "cuda",
    }
    summary = {
        "questions": 1,
        "protocol_sha256": fingerprint(protocol),
        "per_query_sha256": sha256_file(baseline / "per-query.jsonl"),
        "paragraph": {"eligible": 1, "methods": {"ce_top8": {"complete_count": 1, "complete_rate": 1.0}}},
    }
    (baseline / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    (baseline / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return baseline, validator, identity


def test_baseline_binds_full_protocol_and_checkpoint(tmp_path, monkeypatch):
    baseline, validator, identity = make_baseline(tmp_path)
    monkeypatch.setattr(
        "research_agent.learning.cross_encoder_epoch_study.model_identity", lambda _: identity
    )
    assert check_baseline(baseline, validator, Path("model"), 2, 512)["complete_rate"] == 1.0
    validator.reference_digest = "different-candidates"
    with pytest.raises(ValueError, match="不一致"):
        check_baseline(baseline, validator, Path("model"), 2, 512)


def test_baseline_rejects_partial_debug(tmp_path, monkeypatch):
    baseline, validator, identity = make_baseline(tmp_path, partial=True)
    monkeypatch.setattr(
        "research_agent.learning.cross_encoder_epoch_study.model_identity", lambda _: identity
    )
    with pytest.raises(ValueError, match="不完整"):
        check_baseline(baseline, validator, Path("model"), 2, 512)


def test_checkpoint_reproduction_detects_wrong_metric(tmp_path):
    training = {
        "best_trained_model": str(tmp_path / "model"),
        "best_trained_epoch": 1,
        "best_trained_qasper_complete_rate": 0.6,
        "baseline_qasper": {"eligible": 5},
        "selected_for_use": "fine_tuned",
        "selected_model": str(tmp_path / "model"),
    }
    report = tmp_path / "training_report.json"
    report.write_text(json.dumps(training), encoding="utf-8")
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    (evaluation / "per-query.jsonl").write_text("{}\n", encoding="utf-8")
    protocol = {"partial_debug_only": False, "model": {"path": str(tmp_path / "model")}}
    (evaluation / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    summary = {
        "protocol_sha256": fingerprint(protocol),
        "per_query_sha256": sha256_file(evaluation / "per-query.jsonl"),
        "paragraph": {"eligible": 5, "methods": {"ce_top8": {"complete_rate": 0.8}}},
    }
    (evaluation / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        verify(report, evaluation)
    summary["paragraph"]["methods"]["ce_top8"]["complete_rate"] = 0.6
    (evaluation / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    assert verify(report, evaluation)["status"] == "passed"
