import asyncio
import copy
import json

import pytest

from research_agent.learning.ablation import run_ablation
from research_agent.learning.candidate_oracle import diagnose
from research_agent.learning.corpus import RecordedEmbeddingClient, load_corpus_dataset
from scripts.create_teaching_corpus import create_dataset


@pytest.fixture
def toy_experiment(tmp_path):
    source = tmp_path / "dataset"
    create_dataset(source)
    dataset = load_corpus_dataset(source)
    report = asyncio.run(
        run_ablation(
            source, tmp_path / "ablation", client=RecordedEmbeddingClient(source / "vectors.json"), k=3
        )
    )
    return dataset, report


def test_oracle_bounds_actual_rankings_and_preserves_unknowns(toy_experiment):
    dataset, report = toy_experiment
    before = json.dumps(report, sort_keys=True)
    analysis = diagnose(dataset, report)
    assert analysis["dataset_provenance"]["kind"] == "toy"
    assert analysis["embedding_source"]["kind"] == "test_fixture"
    assert analysis["scored_queries"] == 2
    assert any(row["candidate_unjudged"] > 0 for row in analysis["per_query"])
    for row in analysis["per_query"]:
        for method in row["methods"].values():
            for metric, value in method["metrics"].items():
                assert value <= row["oracle_metrics"][metric] + 1e-12
                assert method["oracle_gap"][metric] == pytest.approx(row["oracle_metrics"][metric] - value)
    assert json.dumps(report, sort_keys=True) == before


def test_rejects_tampered_rank_label_and_dataset_identity(toy_experiment):
    dataset, report = toy_experiment
    bad = copy.deepcopy(report)
    bad["dataset_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="数据集或语料"):
        diagnose(dataset, bad)
    bad = copy.deepcopy(report)
    bad["results"]["full"]["per_query"][0]["ranking"][0]["label"] = 2.1
    with pytest.raises(ValueError, match="报告标签"):
        diagnose(dataset, bad)
