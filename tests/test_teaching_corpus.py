"""The instructional fixture must actually work, without pretending to be real data."""

import asyncio

import pytest

from research_agent.learning.ablation import run_ablation
from research_agent.learning.compare_bootstrap import compare_methods
from research_agent.learning.corpus import RecordedEmbeddingClient, load_corpus_dataset
from scripts.create_teaching_corpus import create_dataset


def test_teaching_data_runs_through_real_training_and_comparison(tmp_path):
    source = tmp_path / "toy"
    assert create_dataset(source) == {"kind": "toy", "queries": 6, "chunks": 18, "vectors": 24}
    with pytest.raises(FileExistsError):
        create_dataset(source)
    dataset = load_corpus_dataset(source)
    assert dataset.provenance["kind"] == "toy"
    assert all(len(dataset.select(part)) == 2 for part in ("train", "val", "test"))
    client = RecordedEmbeddingClient(source / "vectors.json")
    assert client.provenance["kind"] == "test_fixture"
    report = asyncio.run(run_ablation(source, tmp_path / "ablation", client=client, k=3))
    assert report["provenance"]["kind"] == "toy"
    assert report["embedding_source"]["kind"] == "test_fixture"
    assert not (tmp_path / "ablation" / "model.json").exists()
    paired = compare_methods(report, "full", "without_semantic", "ndcg@3", samples=100)
    assert paired["scored_queries"] == 2
    assert paired["dataset_kind"] == "toy"
    assert paired["embedding_kind"] == "test_fixture"
