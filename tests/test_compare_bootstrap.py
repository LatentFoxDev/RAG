import copy
import json
import os
import subprocess
import sys

import pytest

from research_agent.learning.compare_bootstrap import compare_methods


def report():
    def row(qid, group, metric, *, split="test"):
        return {
            "query_id": qid,
            "group_id": group,
            "split": split,
            "known_relevant": 0 if metric is None else 1,
            "metrics": None if metric is None else {"ndcg@10": metric},
        }

    return {
        "scope": "full-corpus-retrieval-pooled-judgments",
        "dataset_sha256": "a" * 64,
        "corpus_sha256": "b" * 64,
        "results": {
            "bm25": {
                "k": 10,
                "per_query": [
                    row("a", "g1", 0.2),
                    row("b", "g1", 0.4),
                    row("c", "g2", 0.8),
                    row("d", "g3", None),
                ],
            },
            "rrf": {
                "k": 10,
                "per_query": [
                    row("c", "g2", 0.6),
                    row("b", "g1", 0.8),
                    row("a", "g1", 0.4),
                    row("d", "g3", None),
                ],
            },
        },
    }


def test_paired_bootstrap_preserves_groups_and_uses_group_macro():
    first = compare_methods(report(), "bm25", "rrf", "ndcg@10", seed=41, samples=1000)
    second = compare_methods(report(), "bm25", "rrf", "ndcg@10", seed=41, samples=1000)
    assert first == second
    assert first["baseline_group_macro"] == pytest.approx(0.55)
    assert first["candidate_group_macro"] == pytest.approx(0.6)
    assert first["difference_candidate_minus_baseline"] == pytest.approx(0.05)
    assert first["source_groups"] == 2
    assert first["scored_queries"] == 3
    assert first["omitted_queries_without_known_relevant"] == 1
    assert first["group_outcomes"] == {"candidate_higher": 1, "equal": 0, "candidate_lower": 1}
    assert first["percentile_95_interval"] == pytest.approx([-0.2, 0.3])


def test_equal_methods_give_zero_interval():
    data = report()
    data["results"]["rrf"] = copy.deepcopy(data["results"]["bm25"])
    result = compare_methods(data, "bm25", "rrf", "ndcg@10", samples=100)
    assert result["difference_candidate_minus_baseline"] == 0
    assert result["percentile_95_interval"] == [0, 0]


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_query",
        "different_group",
        "different_split",
        "different_known",
        "eligibility",
        "nan",
        "duplicate",
        "k",
    ],
)
def test_rejects_incomparable_or_invalid_inputs(mutation):
    data = report()
    other = data["results"]["rrf"]
    if mutation == "missing_query":
        other["per_query"].pop()
    elif mutation == "different_group":
        other["per_query"][0]["group_id"] = "other"
    elif mutation == "different_split":
        other["per_query"][0]["split"] = "val"
    elif mutation == "different_known":
        other["per_query"][0]["known_relevant"] = 2
    elif mutation == "eligibility":
        other["per_query"][0]["metrics"] = None
    elif mutation == "nan":
        other["per_query"][0]["metrics"]["ndcg@10"] = float("nan")
    elif mutation == "duplicate":
        other["per_query"].append(other["per_query"][0])
    else:
        other["k"] = 5
    with pytest.raises(ValueError):
        compare_methods(data, "bm25", "rrf", "ndcg@10")


def test_rejects_insufficient_groups_and_sample_bounds():
    data = report()
    for method in data["results"].values():
        for row in method["per_query"]:
            row["group_id"] = "same"
    with pytest.raises(ValueError, match="不足"):
        compare_methods(data, "bm25", "rrf", "ndcg@10")
    with pytest.raises(ValueError, match="重采样"):
        compare_methods(report(), "bm25", "rrf", "ndcg@10", samples=99)


@pytest.mark.parametrize("bad", [None, -1, 1.0, True, "1"])
def test_rejects_invalid_known_relevant_even_if_both_methods_agree(bad):
    data = report()
    for method in data["results"].values():
        method["per_query"][0]["known_relevant"] = bad
    with pytest.raises(ValueError, match="known_relevant"):
        compare_methods(data, "bm25", "rrf", "ndcg@10")


def test_rejects_missing_known_relevant_and_metrics():
    for field in ("known_relevant", "metrics"):
        data = report()
        for method in data["results"].values():
            method["per_query"][0].pop(field)
        with pytest.raises(ValueError, match=field):
            compare_methods(data, "bm25", "rrf", "ndcg@10")


@pytest.mark.parametrize("known,metric", [(0, {"ndcg@10": 0.0}), (1, None)])
def test_rejects_inconsistent_eligibility_even_if_both_methods_agree(known, metric):
    data = report()
    for method in data["results"].values():
        method["per_query"][0]["known_relevant"] = known
        method["per_query"][0]["metrics"] = metric
    with pytest.raises(ValueError, match="不一致"):
        compare_methods(data, "bm25", "rrf", "ndcg@10")


@pytest.mark.parametrize("field", ["dataset_sha256", "corpus_sha256"])
@pytest.mark.parametrize("bad", [None, "", "0" * 63, "z" * 64, 123])
def test_rejects_missing_or_malformed_fingerprints(field, bad):
    data = report()
    data[field] = bad
    with pytest.raises(ValueError, match=field):
        compare_methods(data, "bm25", "rrf", "ndcg@10")


def test_cli_writes_new_report_without_overwriting(tmp_path):
    source = tmp_path / "evaluation.json"
    target = tmp_path / "comparison.json"
    source.write_text(json.dumps(report()), encoding="utf-8")
    args = [
        sys.executable,
        "-m",
        "research_agent.learning.compare_bootstrap",
        str(source),
        "--baseline",
        "bm25",
        "--candidate",
        "rrf",
        "--metric",
        "ndcg@10",
        "--samples",
        "100",
        "--output",
        str(target),
    ]
    env = {**os.environ, "PYTHONUTF8": "1"}
    completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False, env=env)
    assert completed.returncode == 0, completed.stderr
    generated = json.loads(target.read_text(encoding="utf-8"))
    assert len(generated["evaluation_report_sha256"]) == 64
    before = target.read_bytes()
    again = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False, env=env)
    assert again.returncode == 2
    assert target.read_bytes() == before
