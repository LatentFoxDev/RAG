"""Regression tests for the BF16 adapter's evidence and reload checks."""

import hashlib
import json

import pytest

from research_agent.learning.spiqa_bf16_lora_verify import verify
from research_agent.learning.spiqa_evaluate import write_results
from research_agent.learning.spiqa_metrics import measure, summarize


@pytest.fixture
def valid_run(tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    adapter = training / "adapter-epoch1"
    adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"test adapter bytes")
    identity = {"plan_sha256": "a", "protocol_sha256": "b", "image_manifest_sha256": "c"}
    model = str((tmp_path / "base-model").resolve())
    train_protocol = {"quantized": False, "input": identity, "base_model": model}
    report = {"input": identity, "best_trained_epoch": 1, "best_adapter": str(adapter.resolve())}
    (training / "protocol.json").write_text(json.dumps(train_protocol), encoding="utf-8")
    (training / "training_report.json").write_text(json.dumps(report), encoding="utf-8")
    source = {
        "question_id": "q1",
        "paper_id": "p1",
        "reference": "f1",
        "candidates": [{"figure": "f1"}, {"figure": "f2"}],
    }
    measured = [measure(source, [0.75, 0.25])]
    write_results(training / "validation-epoch1", measured, summarize(measured))
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    protocol = {
        "quantized": False,
        "split": "val",
        "modality": "both",
        "input": identity,
        "base_model": model,
        "adapter": str(adapter.resolve()),
        "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    (evaluation / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    write_results(evaluation / "results", measured, summarize(measured))
    return training, evaluation, tmp_path / "audit.json"


def test_bf16_saved_adapter_reproduces_validation(valid_run):
    report = verify(*valid_run)
    assert report["status"] == "passed"
    assert report["precision"] == "bf16"
    assert report["questions"] == 1
    assert report["maximum_absolute_score_difference"] == 0


@pytest.mark.parametrize(
    "changed",
    [
        {"quantized": True},
        {"split": "test"},
        {"modality": "image"},
        {"adapter_sha256": "wrong"},
    ],
)
def test_bf16_audit_rejects_wrong_evaluation_protocol(valid_run, changed):
    training, evaluation, output = valid_run
    protocol_file = evaluation / "protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    protocol.update(changed)
    protocol_file.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError):
        verify(training, evaluation, output)
    assert not output.exists()


def test_bf16_audit_rejects_different_scores(valid_run):
    training, evaluation, output = valid_run
    result = evaluation / "results" / "per-query.jsonl"
    row = json.loads(result.read_text(encoding="utf-8"))
    row["scores"][0] += 0.1
    result.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="未复现"):
        verify(training, evaluation, output)
    assert not output.exists()
