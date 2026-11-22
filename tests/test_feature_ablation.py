import asyncio
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy

import pytest

from research_agent.learning.ablation import MASKS, run_ablation
from research_agent.learning.compare_bootstrap import compare_methods
from research_agent.learning.corpus import RecordedEmbeddingClient, canonical_hash
from research_agent.learning.model import JOINT_FEATURE_NAMES


def fixture(root):
    root.mkdir()
    chunks, queries, labels, vectors = [], [], [], {}

    def record(text, vector):
        vectors[hashlib.sha256(text.encode()).hexdigest()] = vector

    for i, split in enumerate(("train", "train", "val", "test", "test")):
        query = f"topic{i}"
        queries.append({"query_id": f"q{i}", "query": query, "split": split})
        base = [float(j == i) for j in range(6)]
        record(query, base)
        for prefix, title, text, label, similarity in (
            ("p", query, f"{query} useful mechanism", 3, 1.0),
            ("n", "noise", f"{query} {query} {query} irrelevant", 0, 0.1),
            ("u", query, f"{query} unknown", None, 0.7),
        ):
            chunks.append(
                {
                    "id": f"{prefix}{i}",
                    "document_id": f"source-{prefix}{i}",
                    "title": title,
                    "text": text,
                    "locator": "fixture paragraph",
                }
            )
            labels.append({"query_id": f"q{i}", "chunk_id": f"{prefix}{i}", "label": label})
            vector = [similarity * v for v in base]
            vector[5] = 1 - similarity
            record(title + "\n" + text, vector)
    for name, rows in (("corpus", chunks), ("queries", queries), ("qrels", labels)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (root / "dataset.json").write_text('{"kind":"toy"}', encoding="utf-8")
    path = root / "vectors.json"
    path.write_text(
        json.dumps(
            {
                "kind": "test_fixture",
                "endpoint": "https://fixture.test/v1/embeddings",
                "model": "fixture-v1",
                "vectors": vectors,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_experiment_uses_fixed_candidates_and_freezes_all_selections_before_test(tmp_path, monkeypatch):
    import research_agent.learning.ablation as module

    data = tmp_path / "dataset"
    bundle = fixture(data)
    evaluated, selected = [], []
    original_fit, original_collect = module.fit_variant, module.collect_pools

    def fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        name = list(MASKS)[len(selected)]
        assert all(result[1].weights[JOINT_FEATURE_NAMES.index(feature)] == 0 for feature in MASKS[name])
        selected.append(result[0])
        return result

    async def collect(dataset, queries, *args, **kwargs):
        splits = {q["split"] for q in queries}
        if "test" in splits:
            assert len(selected) == len(MASKS)
        evaluated.append(splits)
        return await original_collect(dataset, queries, *args, **kwargs)

    monkeypatch.setattr(module, "fit_variant", fit)
    monkeypatch.setattr(module, "collect_pools", collect)
    output = tmp_path / "result"
    report = asyncio.run(run_ablation(data, output, client=RecordedEmbeddingClient(bundle), seed=12, k=2))
    assert evaluated == [{"train", "val"}, {"test"}]
    assert set(report["variants"]) == set(MASKS)
    assert report["scope"] == "full-corpus-retrieval-pooled-judgments"
    assert report["results"]["full"] == report["variants"]["full"]["test"]
    assert report["training_pairs"] > 0
    assert report["provenance"]["kind"] == "toy"
    assert report["embedding_source"]["kind"] == "test_fixture"
    assert (output / "ablation_report.json").is_file()
    assert not (output / "model.json").exists()
    for name, result in report["variants"].items():
        assert set(result["removed_features"]) == set(MASKS[name])
        assert set(result["retained_features"]) | set(result["removed_features"]) == set(JOINT_FEATURE_NAMES)
        assert len(result["test"]["per_query"]) == 2
    assert "rrf_score" in report["variants"]["without_semantic"]["removed_features"]
    paired = compare_methods(report, "full", "without_semantic", "ndcg@2", seed=11, samples=100)
    assert paired["source_groups"] == 2
    assert paired["scored_queries"] == 2
    assert paired["dataset_sha256"] == report["dataset_sha256"]
    assert paired["corpus_sha256"] == report["corpus_sha256"]
    broken = dict(report, results={"full": report["results"]["full"]})
    with pytest.raises(ValueError, match="不同且存在"):
        compare_methods(broken, "full", "without_semantic", "ndcg@2", samples=100)
    for mutation in (
        "missing_pool",
        "pool_hash",
        "result_drift",
        "mask",
        "unfrozen",
        "outside_pool",
        "test_selection",
    ):
        broken = deepcopy(report)
        if mutation == "missing_pool":
            del broken["test_candidate_pools"]
        elif mutation == "pool_hash":
            broken["test_candidate_pools_sha256"] = "0" * 64
        elif mutation == "result_drift":
            broken["results"]["full"]["k"] = 5
        elif mutation == "mask":
            broken["variants"]["without_semantic"]["removed_features"] = []
        elif mutation == "unfrozen":
            broken["selection"] = "selected on test"
        elif mutation == "test_selection":
            variant = broken["variants"]["full"]
            variant["selected_C"] = next(
                row["C"] for row in variant["validation_candidates"] if row["C"] != variant["selected_C"]
            )
        else:
            row = broken["results"]["full"]["per_query"][0]
            row["ranking"][0]["chunk_id"] = "not-in-candidate-pool"
            broken["variants"]["full"]["test"] = deepcopy(broken["results"]["full"])
        with pytest.raises(ValueError):
            compare_methods(broken, "full", "without_semantic", "ndcg@2", samples=100)
    # Even an altered pool with a recomputed hash cannot legitimize rankings outside it.
    broken = deepcopy(report)
    qid = next(iter(broken["test_candidate_pools"]))
    broken["test_candidate_pools"][qid] = ["other"]
    broken["test_candidate_pools_sha256"] = canonical_hash(broken["test_candidate_pools"])
    with pytest.raises(ValueError, match="固定候选池"):
        compare_methods(broken, "full", "without_semantic", "ndcg@2", samples=100)
    with pytest.raises(FileExistsError):
        asyncio.run(run_ablation(data, output, client=RecordedEmbeddingClient(bundle), k=2))


def test_test_labels_do_not_choose_hyperparameters(tmp_path):
    data = tmp_path / "dataset"
    bundle = fixture(data)
    first = asyncio.run(run_ablation(data, tmp_path / "first", client=RecordedEmbeddingClient(bundle), k=2))
    path = data / "qrels.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["query_id"] == "q3" and row["label"] is not None:
            row["label"] = 3 - row["label"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    second = asyncio.run(run_ablation(data, tmp_path / "second", client=RecordedEmbeddingClient(bundle), k=2))
    for name in MASKS:
        assert first["variants"][name]["selected_C"] == second["variants"][name]["selected_C"]
        assert first["variants"][name]["validation"] == second["variants"][name]["validation"]


def test_embedding_is_required_and_no_output_created(tmp_path):
    with pytest.raises(ValueError, match="Embedding"):
        asyncio.run(run_ablation("ignored", tmp_path / "result", client=None))
    assert not (tmp_path / "result").exists()


def test_command_line_runs_offline_and_only_writes_report(tmp_path):
    data = tmp_path / "dataset"
    bundle = fixture(data)
    output = tmp_path / "cli-result"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "research_agent.learning.ablation",
            "--dataset",
            str(data),
            "--output",
            str(output),
            "--embedding-bundle",
            str(bundle),
            "--k",
            "2",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert set(json.loads(result.stdout)) == set(MASKS)
    assert (output / "ablation_report.json").exists()
    assert not (output / "model.json").exists()
