import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from research_agent.learning.corpus import RecordedEmbeddingClient, load_corpus_dataset
from research_agent.learning.cross_encoder import train_cross_encoder
from research_agent.learning.data import load_examples, split_examples, split_manifest
from research_agent.learning.evaluate import ranking_metrics
from research_agent.learning.evaluate_corpus import collect_pools, retrieval_policy, run_evaluation
from research_agent.learning.model import LinearRanker, load_ranker
from research_agent.learning.train import train_ranker
from research_agent.learning.train_joint import train_joint, training_pairs
from research_agent.retrieval import rank_chunks
from research_agent.semantic import EmbeddingError, hybrid_retrieve


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def labelled_pairs(explicit=True):
    result = []
    for i in range(8):
        query = f"topic{i}"
        row = {
            "query": query,
            "query_id": f"q{i}",
            "positive": {"id": f"p{i}", "title": query, "text": f"{query} describes useful mechanisms."},
            "negative": {"id": f"n{i}", "title": "noise", "text": f"{query} {query} {query} unrelated."},
            "metadata": {"toy": True},
        }
        if explicit:
            row["split"] = "train" if i < 5 else "val" if i == 5 else "test"
        result.append(row)
    return result


def test_real_cpu_fit_save_load_and_serving_rank(tmp_path):
    path = write_rows(tmp_path / "train.jsonl", labelled_pairs())
    report = train_ranker(path, tmp_path / "trained", seed=12, k=1)
    model_path = tmp_path / "trained" / "model.json"
    model = load_ranker(model_path)
    assert any(weight != 0 for weight in model.weights)
    assert report["training_pairs"] == 5
    assert set(report["metrics"]) == {"train", "val", "test"}
    assert set(report["metrics"]["test"]) == {"bm25", "linear"}
    assert report["metrics"]["test"]["linear"]["ndcg@1"] == 1.0
    assert any("toy" in warning for warning in report["warnings"])
    examples = load_examples(path)
    heldout = [row.chunk() for row in examples if row.query == "topic7"]
    ranked = rank_chunks("topic7", heldout, ranker_path=str(model_path))
    assert ranked[0]["id"] == "p7"
    assert ranked[0]["text"] == heldout[0]["text"]
    disk_report = json.loads((tmp_path / "trained" / "training_report.json").read_text(encoding="utf-8"))
    assert disk_report == report
    assert not list((tmp_path / "trained").glob("*.pkl"))


def test_training_is_repeatable_and_does_not_overwrite(tmp_path):
    path = write_rows(tmp_path / "train.jsonl", labelled_pairs(False))
    first = train_ranker(path, tmp_path / "first", seed=7, k=2)
    second = train_ranker(path, tmp_path / "second", seed=7, k=2)
    assert first["metrics"] == second["metrics"]
    assert first["splits"] == second["splits"]
    assert (
        load_ranker(tmp_path / "first" / "model.json").weights
        == load_ranker(tmp_path / "second" / "model.json").weights
    )
    with pytest.raises(ValueError, match="已存在"):
        train_ranker(path, tmp_path / "first")


def test_grouped_split_disjoint_and_input_order_independent(tmp_path):
    rows = labelled_pairs(False)
    first = split_examples(load_examples(write_rows(tmp_path / "one.jsonl", rows)), seed=15)
    second = split_examples(load_examples(write_rows(tmp_path / "two.jsonl", rows[::-1])), seed=15)
    assert split_manifest(first) == split_manifest(second)
    ids = {name: {row.group_id for row in part} for name, part in first.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


def test_normalized_query_cannot_leak_under_different_ids(tmp_path):
    rows = labelled_pairs()
    rows[5]["query"] = "ＴＯＰＩＣ０"  # NFKC + case-fold of training topic0.
    examples = load_examples(write_rows(tmp_path / "leak.jsonl", rows))
    with pytest.raises(ValueError, match="泄漏"):
        split_examples(examples)


def test_query_id_groups_paraphrases_and_rejects_cross_split(tmp_path):
    rows = labelled_pairs()
    rows[5]["query_id"] = rows[0]["query_id"]
    with pytest.raises(ValueError, match="泄漏"):
        split_examples(load_examples(write_rows(tmp_path / "leak.jsonl", rows)))


def test_mixed_explicit_automatic_splits_rejected(tmp_path):
    rows = labelled_pairs()
    rows[0].pop("split")
    with pytest.raises(ValueError, match="所有行"):
        split_examples(load_examples(write_rows(tmp_path / "mixed.jsonl", rows)))


@pytest.mark.parametrize(
    "row",
    [
        {"text": "missing query", "label": 1},
        {"query": "q", "text": "missing label"},
        {"query": "q", "positive": "missing negative"},
        {"query": "q", "text": "x", "label": -1},
        {"query": "q", "text": "x", "label": True},
        {"query": "q", "text": "x", "label": 1, "split": "unknown"},
    ],
)
def test_missing_or_invalid_training_fields_report_line(tmp_path, row):
    path = write_rows(tmp_path / "invalid.jsonl", [row])
    with pytest.raises(ValueError, match="第 1 行"):
        load_examples(path)


def test_insufficient_groups_and_contradictory_labels(tmp_path):
    path = write_rows(tmp_path / "one.jsonl", labelled_pairs(False)[:1])
    with pytest.raises(ValueError, match="3 个"):
        split_examples(load_examples(path))
    path = write_rows(
        tmp_path / "contradiction.jsonl",
        [
            {"query": "q", "text": "identical", "label": 1},
            {"query": "q", "text": "identical", "label": 0},
        ],
    )
    with pytest.raises(ValueError, match="冲突"):
        load_examples(path)


def test_metrics_have_known_values_and_count_missing_candidates():
    metrics = ranking_metrics([1, 0, 1], [1, 0, 2], k=2)
    assert metrics["mrr@2"] == 0.5
    assert metrics["recall@2"] == 0.5
    assert metrics["ndcg@2"] == pytest.approx(0.38685280723454163)
    assert ranking_metrics([1, 0], [], k=1) == {"ndcg@1": 0.0, "mrr@1": 0.0, "recall@1": 0.0}


def test_toy_chinese_data_trains_through_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "research_agent.learning",
            "--data",
            str(root / "examples" / "training" / "toy_pairs.jsonl"),
            "--output",
            str(tmp_path / "cli-model"),
            "--seed",
            "42",
            "--k",
            "1",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    model = load_ranker(tmp_path / "cli-model" / "model.json")
    assert model.metadata["toy"] is True
    assert "test" in json.loads(result.stdout)


def test_optional_gpu_entrypoint_does_not_download_by_default(tmp_path):
    with pytest.raises(ValueError, match="allow-download"):
        train_cross_encoder("unused.jsonl", str(tmp_path / "gpu"), "remote/model")
    assert not (tmp_path / "gpu").exists()


def corpus_fixture(root):
    """Synthetic fixture with independent source families; never a quality benchmark."""
    root.mkdir()
    chunks, queries, labels, vectors = [], [], [], {}

    def record(text, vector):
        vectors[hashlib.sha256(text.encode()).hexdigest()] = vector

    for i, split in enumerate(("train", "train", "val", "test")):
        query = f"topic{i}"
        queries.append(
            {
                "query_id": f"q{i}",
                "query": query,
                "split": split,
                "language": "en",
                "answerability": "answerable",
            }
        )
        qvector = [float(j == i) for j in range(5)]
        record(query, qvector)
        for prefix, title, text, label, similarity in (
            ("p", query, f"{query} useful mechanism", 3, 1.0),
            ("n", "noise", f"{query} {query} {query} unrelated", 0, 0.1),
            ("u", query, f"{query} uncertain", None, 0.7),
        ):
            row = {
                "id": f"{prefix}{i}",
                "document_id": f"source-{prefix}{i}",
                "title": title,
                "text": text,
                "locator": "fixture paragraph 1",
            }
            chunks.append(row)
            labels.append({"query_id": f"q{i}", "chunk_id": row["id"], "label": label})
            vector = [similarity * x for x in qvector]
            vector[4] = 1 - similarity
            record(title + "\n" + text, vector)
    queries.append(
        {
            "query_id": "q-none",
            "query": "noanswer",
            "split": "test",
            "answerability": "unanswerable",
            "language": "en",
        }
    )
    record("noanswer", [0, 0, 0, 0, -1])
    write_rows(root / "corpus.jsonl", chunks)
    write_rows(root / "queries.jsonl", queries)
    write_rows(root / "qrels.jsonl", labels)
    (root / "dataset.json").write_text(json.dumps({"kind": "toy", "description": "test fixture"}))
    bundle = root / "vectors.json"
    bundle.write_text(
        json.dumps(
            {
                "kind": "test_fixture",
                "endpoint": "https://fixture.test/v1/embeddings",
                "model": "fixture-v1",
                "vectors": vectors,
            }
        )
    )
    return chunks, queries, labels, bundle


@pytest.mark.parametrize(
    "leak_type", ["same-source", "paraphrase", "normalized-query", "explicit-source", "duplicate-evidence"]
)
def test_corpus_split_rejects_source_and_paraphrase_leakage(tmp_path, leak_type):
    root = tmp_path / "dataset"
    chunks, queries, labels, _ = corpus_fixture(root)
    if leak_type == "same-source":
        chunks[6]["source_group"] = chunks[0]["document_id"]
    elif leak_type == "paraphrase":
        queries[0]["group_id"] = queries[2]["group_id"] = "shared-question"
    elif leak_type == "normalized-query":
        queries[2]["query"] = "ＴＯＰＩＣ０"
    elif leak_type == "duplicate-evidence":
        chunks[6]["text"] = chunks[0]["text"]
    else:
        queries[0]["source_groups"] = queries[2]["source_groups"] = ["same-paper-family"]
    write_rows(root / "corpus.jsonl", chunks)
    write_rows(root / "queries.jsonl", queries)
    with pytest.raises(ValueError, match="泄漏"):
        load_corpus_dataset(root)


def test_shared_negative_source_does_not_merge_all_queries(tmp_path):
    root = tmp_path / "dataset"
    _, _, labels, _ = corpus_fixture(root)
    labels.append({"query_id": "q2", "chunk_id": "n0", "label": 0})
    write_rows(root / "qrels.jsonl", labels)
    dataset = load_corpus_dataset(root)
    assert dataset.groups["q0"] != dataset.groups["q2"]
    assert dataset.judgments["q0"]["u0"] is None


@pytest.mark.parametrize("conflict", [False, True])
def test_source_group_cannot_split_the_same_document(tmp_path, conflict):
    root = tmp_path / "dataset"
    chunks, _, _, _ = corpus_fixture(root)
    chunks[6]["document_id"] = chunks[0]["document_id"]
    chunks[0]["source_group"] = "shared-paper-family"
    if conflict:
        chunks[6]["source_group"] = "conflicting-paper-family"
    write_rows(root / "corpus.jsonl", chunks)
    with pytest.raises(ValueError, match="冲突" if conflict else "泄漏"):
        load_corpus_dataset(root)


@pytest.mark.parametrize(
    "change",
    [
        {"query_id": []},
        {"chunk_id": "not-in-corpus"},
        {"label": True},
        {"label": 4},
    ],
)
def test_corpus_invalid_judgments_fail_clearly(tmp_path, change):
    root = tmp_path / "dataset"
    _, _, labels, _ = corpus_fixture(root)
    labels[0].update(change)
    write_rows(root / "qrels.jsonl", labels)
    with pytest.raises(ValueError):
        load_corpus_dataset(root)


def test_full_corpus_evaluation_counts_unretrieved_positives_and_unjudged(tmp_path):
    root = tmp_path / "dataset"
    chunks, _, labels, _ = corpus_fixture(root)
    chunks.append(
        {
            "id": "missed",
            "document_id": "missed-source",
            "title": "synonym",
            "text": "semantic counterpart",
            "locator": "fixture only",
        }
    )
    labels.append({"query_id": "q3", "chunk_id": "missed", "label": 1})
    write_rows(root / "corpus.jsonl", chunks)
    write_rows(root / "qrels.jsonl", labels)
    report = asyncio.run(run_evaluation(root, tmp_path / "evaluation", k=10))
    assert report["chunks"] == 13
    result = report["results"]["bm25"]
    assert result["query_count"] == 2
    assert result["scored_queries"] == 1
    assert result["queries_without_known_relevant"] == 1
    assert result["macro_query"]["recall@10"] == 0.5
    query = next(q for q in result["per_query"] if q["query_id"] == "q3")
    assert query["candidate_recall_known"] == 0.5
    assert query["unjudged_returned"] == 1
    assert {r["chunk_id"] for r in query["ranking"]} == {"p3", "n3", "u3"}
    assert next(r for r in query["ranking"] if r["chunk_id"] == "u3")["label"] is None
    assert report["unavailable_methods"] == ["vector", "rrf"]
    assert not (tmp_path / "evaluation" / "embedding_cache").exists()
    assert report["runtime"]["source_sha256"]["retrieval.py"]
    with pytest.raises(FileExistsError):
        asyncio.run(run_evaluation(root, tmp_path / "evaluation"))


def test_joint_pairs_exclude_unknown_labels_and_do_not_inject_gold(tmp_path):
    root = tmp_path / "dataset"
    corpus_fixture(root)
    dataset = load_corpus_dataset(root)
    queries = dataset.select("train")
    policy = retrieval_policy()
    pools, _ = asyncio.run(collect_pools(dataset, queries, None, tmp_path / "cache", policy))
    matrix, targets, weights, detail = training_pairs(
        dataset, queries, pools, seed=42, rerank_limit=40, max_pairs_per_query=512
    )
    assert len(matrix) == len(targets) == len(weights) == 4
    assert sum(weights) == 2  # Each query has equal total weight.
    assert [row["judged"] for row in detail] == [2, 2]
    assert matrix[0] == [-x for x in matrix[1]]
    assert targets == [1, 0, 1, 0]
    pools = {qid: [row for row in pool if row["id"].startswith("u")] for qid, pool in pools.items()}
    with pytest.raises(ValueError, match="不会注入"):
        training_pairs(dataset, queries, pools, seed=42, rerank_limit=40, max_pairs_per_query=512)


def test_real_joint_cpu_fit_replays_exact_online_pipeline_and_is_reproducible(tmp_path):
    root = tmp_path / "dataset"
    corpus_fixture(root)
    client = RecordedEmbeddingClient(root / "vectors.json")
    output = tmp_path / "joint"
    report = asyncio.run(train_joint(root, output, client=client, seed=12, k=2))
    second = asyncio.run(train_joint(root, tmp_path / "repeat", client=client, seed=12, k=2))
    model = load_ranker(output / "model.json")
    assert model.version == 2
    assert len(model.weights) == 13
    assert any(model.weights)
    assert report["training_pairs"] == 2
    assert report["metrics"] == second["metrics"]
    assert model.weights == load_ranker(tmp_path / "repeat" / "model.json").weights
    assert set(report["metrics"]["test"]) == {"bm25", "vector", "rrf", "linear"}
    assert report["embedding_source"]["kind"] == "test_fixture"
    dataset = load_corpus_dataset(root)
    query = next(q for q in dataset.queries if q["query_id"] == "q3")
    online = asyncio.run(
        hybrid_retrieve(
            query["query"], dataset.chunks, client, 2, tmp_path / "online-cache", str(output / "model.json")
        )
    )
    offline = next(q for q in report["metrics"]["test"]["linear"]["per_query"] if q["query_id"] == "q3")
    assert [r["id"] for r in online] == [r["chunk_id"] for r in offline["ranking"]]
    assert [r["score"] for r in online] == [r["score"] for r in offline["ranking"]]
    traces = [json.loads(line) for line in (output / "features.jsonl").read_text().splitlines()]
    online_by_id = {r["id"]: r for r in online}
    for row in traces:
        if row["query_id"] == "q3" and row["chunk_id"] in online_by_id:
            assert model.score(row["features"]) == online_by_id[row["chunk_id"]]["score"]
    assert any(row["label"] is None for row in traces)
    evaluated = asyncio.run(
        run_evaluation(root, tmp_path / "evaluation", client=client, ranker_path=output / "model.json", k=2)
    )
    assert evaluated["results"]["linear"] == report["metrics"]["test"]["linear"]
    with pytest.raises(ValueError, match="配置与"):
        asyncio.run(
            run_evaluation(
                root, tmp_path / "wrong", client=client, ranker_path=output / "model.json", rerank_limit=20
            )
        )
    assert not (tmp_path / "wrong").exists()


def test_test_labels_do_not_choose_joint_weights_or_regularization(tmp_path):
    root = tmp_path / "dataset"
    _, _, labels, _ = corpus_fixture(root)
    first = asyncio.run(train_joint(root, tmp_path / "first", k=1, seed=7))
    for row in labels:
        if row["query_id"] == "q3" and row["label"] is not None:
            row["label"] = 3 if row["chunk_id"] == "n3" else 0
    write_rows(root / "qrels.jsonl", labels)
    second = asyncio.run(train_joint(root, tmp_path / "second", k=1, seed=7))
    assert first["selected_C"] == second["selected_C"]
    assert first["validation_candidates"] == second["validation_candidates"]
    assert (
        load_ranker(tmp_path / "first" / "model.json").weights
        == load_ranker(tmp_path / "second" / "model.json").weights
    )
    assert first["metrics"]["test"] != second["metrics"]["test"]


def test_recorded_embeddings_never_invent_missing_vectors(tmp_path):
    root = tmp_path / "dataset"
    _, _, _, bundle = corpus_fixture(root)
    client = RecordedEmbeddingClient(bundle)
    with pytest.raises(EmbeddingError, match="缺少"):
        asyncio.run(client.embed(["not in recording"]))


def test_corpus_evaluation_keeps_legacy_online_scoring_and_reports_effective_policy(tmp_path):
    root = tmp_path / "dataset"
    corpus_fixture(root)
    path = tmp_path / "v1.json"
    LinearRanker((0, 0, 0, 1, 0, 0)).save(path)
    report = asyncio.run(run_evaluation(root, tmp_path / "eval", ranker_path=path, k=2))
    expected = rank_chunks("topic3", load_corpus_dataset(root).chunks, limit=2, ranker_path=str(path))
    actual = next(q for q in report["results"]["linear"]["per_query"] if q["query_id"] == "q3")
    assert [r["chunk_id"] for r in actual["ranking"]] == [r["id"] for r in expected]
    assert [r["score"] for r in actual["ranking"]] == [r["score"] for r in expected]
    assert report["linear_policy"]["model_version"] == 1
    assert report["linear_policy"]["rerank_limit"] is None
    with pytest.raises(ValueError, match="v1 线上召回"):
        asyncio.run(run_evaluation(root, tmp_path / "invalid", ranker_path=path, rrf_k=20))


def test_corpus_evaluation_replays_legacy_hybrid_pool_statistics(tmp_path):
    root = tmp_path / "dataset"
    _, _, _, bundle = corpus_fixture(root)
    client = RecordedEmbeddingClient(bundle)
    path = tmp_path / "v1.json"
    LinearRanker((1, 0, 0, 0, 0, 0)).save(path)
    report = asyncio.run(run_evaluation(root, tmp_path / "eval", client=client, ranker_path=path, k=2))
    expected = asyncio.run(
        hybrid_retrieve("topic3", load_corpus_dataset(root).chunks, client, 2, tmp_path / "online", str(path))
    )
    actual = next(q for q in report["results"]["linear"]["per_query"] if q["query_id"] == "q3")
    assert [r["score"] for r in actual["ranking"]] == [r["score"] for r in expected]
    assert [r["chunk_id"] for r in actual["ranking"]] == [r["id"] for r in expected]
    assert report["linear_policy"]["feature_statistics"] == "fused_rerank_pool"


@pytest.mark.parametrize("module", ["train_joint", "evaluate_corpus"])
def test_corpus_cli_runs_without_external_models(tmp_path, module):
    root = tmp_path / "dataset"
    corpus_fixture(root)
    output = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            f"research_agent.learning.{module}",
            "--dataset",
            str(root),
            "--output",
            str(output),
            "--k",
            "2",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)
    assert not (output / "embedding_cache").exists()
