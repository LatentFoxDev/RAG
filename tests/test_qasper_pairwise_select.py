import json

import pytest

from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_pairwise_select import select
from research_agent.learning.qasper_rerank import fingerprint


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def prepare(tmp_path):
    baseline, runs = tmp_path / "baseline", tmp_path / "runs"
    baseline.mkdir()
    runs.mkdir()
    (baseline / "per-query.jsonl").write_text("{}\n", encoding="utf-8")
    identity = {"path": "/fixture/model", "files_sha256": {"model": "abc"}}
    protocol = {"partial_debug_only": False, "model": identity}
    write(baseline / "protocol.json", protocol)
    write(
        baseline / "summary.json",
        {
            "protocol_sha256": fingerprint(protocol),
            "per_query_sha256": sha256_file(baseline / "per-query.jsonl"),
            "paragraph": {"methods": {"ce_top8": {"complete_rate": 0.5, "complete_count": 5}}},
        },
    )
    for name, score in (("random_bce", 0.6), ("random_ranknet", 0.7), ("mixed_bce", 0.6)):
        report = {
            "initial_model": identity,
            "baseline_qasper": {"complete_rate": 0.5},
            "best_trained_epoch": 1,
            "best_trained_qasper_complete_rate": score,
            "best_trained_model": "/fixture/" + name,
            "objective": "ranknet" if name == "random_ranknet" else "paired_bce",
            "data_sha256": "mixed" if name == "mixed_bce" else "random",
            "seed": 42,
            "epochs": 2,
            "gpu_workers": 4,
            "queries_per_gpu_batch": 1,
            "max_length": 512,
            "eval_batch_size": 2,
            "learning_rate": 5e-6,
            "train_queries": 8,
            "optimizer_steps_per_epoch": 2,
            "warmup_steps": 1,
            "global_query_passage_pairs_per_batch": 8,
            "splits": {},
        }
        write(runs / f"train-{name}/training_report.json", report)
        write(
            runs / f"eval-{name}/epoch_verification.json",
            {"status": "passed", "best_trained_epoch": 1, "qasper_complete_rate": score},
        )
    manifest = tmp_path / "mixed-manifest.json"
    write(
        manifest,
        {
            "random_sha256": "random",
            "mixed_sha256": "mixed",
            "train_queries": 8,
            "train_negative_counts": {"random": 4, "hard": 4},
        },
    )
    return baseline, runs, manifest


def test_frozen_selection_uses_dev_and_rejects_changed_training_settings(tmp_path):
    baseline, runs, manifest = prepare(tmp_path)
    result = select(baseline, runs, tmp_path / "selection.json", manifest)
    assert result["selected"]["name"] == "random_ranknet"
    path = runs / "train-mixed_bce/training_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["learning_rate"] = 1e-3
    write(path, report)
    with pytest.raises(ValueError, match="训练设置"):
        select(baseline, runs, tmp_path / "invalid.json", manifest)
