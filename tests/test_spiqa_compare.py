import json

import pytest

from research_agent.learning.spiqa_compare import compare
from research_agent.learning.spiqa_evaluate import write_results
from research_agent.learning.spiqa_metrics import measure, summarize


def make_run(root, name, *, scores, split="test", swap_candidates=False):
    output = root / name
    output.mkdir()
    identity = {"plan_sha256": "p", "protocol_sha256": "s", "image_manifest_sha256": "i"}
    (output / "protocol.json").write_text(json.dumps({"split": split, "input": identity}), encoding="utf-8")
    figures = ["a", "b"] if not swap_candidates else ["b", "a"]
    row = {
        "question_id": "q",
        "paper_id": "p",
        "reference": "a",
        "candidates": [{"figure": figure} for figure in figures],
    }
    measured = [measure(row, scores)]
    write_results(output / "results", measured, summarize(measured))
    return output


def test_comparison_reports_paired_metric_and_rejects_candidate_drift(tmp_path):
    before = make_run(tmp_path, "before", scores=[0.0, 1.0])
    after = make_run(tmp_path, "after", scores=[1.0, 0.0])
    result = compare(before, after, tmp_path / "comparison", samples=20)
    assert result["before_summary"]["hit_at_1"] == 0
    assert result["after_summary"]["hit_at_1"] == 1
    assert result["paired_paper_bootstrap"]["hit_at_1"]["bootstrap_95_percentile"] == [1.0, 1.0]
    drifted = make_run(tmp_path, "drifted", scores=[1.0, 0.0], swap_candidates=True)
    with pytest.raises(ValueError, match="候选"):
        compare(before, drifted, tmp_path / "invalid", samples=20)


def test_comparison_rejects_wrong_split_and_tampered_ranking(tmp_path):
    before = make_run(tmp_path, "before", scores=[0.0, 1.0])
    wrong_split = make_run(tmp_path, "validation", scores=[1.0, 0.0], split="val")
    with pytest.raises(ValueError, match="划分"):
        compare(before, wrong_split, tmp_path / "split", samples=20)
    rows = before / "results" / "per-query.jsonl"
    item = json.loads(rows.read_text(encoding="utf-8"))
    item["ranking"].reverse()
    rows.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        compare(before, before, tmp_path / "tampered", samples=20)
