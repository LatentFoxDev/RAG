import json

import pytest

from research_agent.learning.spiqa_metrics import measure, summarize
from research_agent.learning.spiqa_select_study import select


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def make_study(tmp_path, name, baseline, trained, *, image_hash="same"):
    root, data = tmp_path / name, tmp_path / f"{name}-data"
    root.mkdir()
    data.mkdir()
    adapter = root / "adapter-epoch1"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
    row = {
        "question_id": "q",
        "paper_id": "p",
        "reference": "a",
        "candidates": [{"figure": "a", "image": "images/a"}, {"figure": "b", "image": "images/b"}],
    }
    write_json(data / "plan.json", {"train": [], "val": [row], "test": [row]})
    write_json(data / "image_sha256.json", {"images/a": image_hash, "images/b": image_hash})
    rows = [measure(row, baseline)], [measure(row, trained)]
    for epoch, values in enumerate(rows):
        directory = root / f"validation-epoch{epoch}"
        directory.mkdir()
        (directory / "per-query.jsonl").write_text(json.dumps(values[0]) + "\n", encoding="utf-8")
    write_json(root / "protocol.json", {"input": name, "train_examples": 2, "base_model": "same"})
    write_json(
        root / "training_report.json",
        {
            "baseline_validation": summarize(rows[0]),
            "best_trained_epoch": 1,
            "best_adapter": str(adapter),
            "history": [{"epoch": 1, "validation": summarize(rows[1])}],
        },
    )
    return root, data


def test_selects_by_validation_and_rejects_mismatched_images(tmp_path):
    pilot, pilot_data = make_study(tmp_path, "pilot", [0.0, 1.0], [1.0, 0.0])
    expanded, expanded_data = make_study(tmp_path, "expanded", [0.0, 1.0], [0.0, 1.0])
    result = select(pilot, expanded, pilot_data, expanded_data, tmp_path / "selection.json")
    assert result["selected"]["name"] == "pilot"
    write_json(expanded_data / "image_sha256.json", {"images/a": "changed", "images/b": "same"})
    with pytest.raises(ValueError, match="哈希"):
        select(pilot, expanded, pilot_data, expanded_data, tmp_path / "invalid.json")
