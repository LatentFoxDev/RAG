"""Corpus-wide retrieval comparisons, with explicit incomplete-judgment accounting."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.corpus import CorpusDataset, RecordedEmbeddingClient, load_corpus_dataset
from research_agent.learning.evaluate import ranking_metrics
from research_agent.learning.model import LinearRanker, load_ranker
from research_agent.retrieval import LexicalSnapshot, rank_pool
from research_agent.semantic import (
    AsyncEmbeddingClient,
    EmbeddingCorpusSnapshot,
    embedding_identity,
    retrieve_pool,
)


def retrieval_policy(client=None, candidate_limit=100, rrf_k=60, rerank_limit=40):
    from research_agent.learning.model import validate_retrieval_policy

    policy = dict(
        candidate_limit=candidate_limit,
        rrf_k=rrf_k,
        rerank_limit=rerank_limit,
        embedding=embedding_identity(client),
        feature_version="joint-v2-corpus-bm25",
    )
    validate_retrieval_policy(policy)
    return policy


async def collect_pools(
    dataset: CorpusDataset, queries: list[dict], client, cache_dir, policy, embedding_snapshot=None
):
    pools, timings = {}, {}
    preparation_start = time.perf_counter()
    snapshot = LexicalSnapshot(dataset.chunks)
    if client is not None and embedding_snapshot is None:
        embedding_snapshot = EmbeddingCorpusSnapshot(dataset.chunks, client, cache_dir)
    preparation_seconds = time.perf_counter() - preparation_start
    for index, query in enumerate(queries):
        start = time.perf_counter()
        pools[query["query_id"]] = await retrieve_pool(
            query["query"],
            dataset.chunks,
            client,
            cache_dir,
            candidate_limit=policy["candidate_limit"],
            rrf_k=policy["rrf_k"],
            snapshot=snapshot,
            embedding_snapshot=embedding_snapshot,
        )
        # Charge snapshot construction to the first query; otherwise the
        # aggregate would omit a real cost and look artificially faster.
        timings[query["query_id"]] = time.perf_counter() - start + (preparation_seconds if index == 0 else 0)
    return pools, timings


def evaluate_pools(
    dataset: CorpusDataset,
    queries: list[dict],
    pools: dict,
    mode: str,
    *,
    k: int = 10,
    model: LinearRanker | None = None,
    rerank_limit: int = 40,
    rankings: dict | None = None,
) -> dict:
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("评估 k 必须为 1 至 100")
    ids = [c["id"] for c in dataset.chunks]
    positions = {cid: i for i, cid in enumerate(ids)}
    per_query = []
    for query in queries:
        qid = query["query_id"]
        pool = pools[qid]
        ranked = (
            rankings[qid]
            if rankings is not None
            else rank_pool(pool, k, mode, model, rerank_limit, query=query["query"])
        )
        judgments = dataset.judgments[qid]
        judged = {cid: label for cid, label in judgments.items() if label is not None}
        relevant = {cid for cid, label in judged.items() if label > 0}
        # Unjudged results retain their rank, receive zero gain for pooled estimates,
        # and are explicitly counted. They never become negative training labels.
        values = [judged.get(cid, 0.0) for cid in ids]
        metrics = ranking_metrics(values, [positions[r["id"]] for r in ranked], k) if relevant else None
        eligible_pool = (
            pool[:rerank_limit]
            if mode == "linear"
            else [
                r
                for r in pool
                if mode == "rrf" or r["bm25_rank" if mode == "bm25" else "semantic_rank"] is not None
            ]
        )
        per_query.append(
            {
                "query_id": qid,
                "group_id": dataset.groups[qid],
                "split": query["split"],
                "language": query.get("language", "unspecified"),
                "answerability": query.get("answerability", "unknown"),
                "metrics": metrics,
                "known_relevant": len(relevant),
                "judged_count": len(judged),
                "judged_at_k": sum(r["id"] in judged for r in ranked) / k,
                "unjudged_returned": sum(r["id"] not in judged for r in ranked),
                "candidate_recall_known": len(relevant & {r["id"] for r in eligible_pool}) / len(relevant)
                if relevant and rankings is None
                else None,
                "ranking": [
                    {
                        "chunk_id": r["id"],
                        "score": r["score"],
                        "label": judgments.get(r["id"]),
                        "method": r.get("retrieval_method", "linear_v1"),
                    }
                    for r in ranked
                ],
            }
        )
    scored = [q for q in per_query if q["metrics"] is not None]

    def average(rows):
        return (
            {name: sum(r["metrics"][name] for r in rows) / len(rows) for name in rows[0]["metrics"]}
            if rows
            else None
        )

    groups, languages = defaultdict(list), defaultdict(list)
    for q in scored:
        groups[q["group_id"]].append(q)
        languages[q["language"]].append(q)
    grouped = [{"metrics": average(rows)} for rows in groups.values()]
    return {
        "mode": mode,
        "k": k,
        "query_count": len(queries),
        "scored_queries": len(scored),
        "queries_without_known_relevant": len(queries) - len(scored),
        "macro_query": average(scored),
        "macro_source_group": average(grouped),
        "by_language": {
            name: {"queries": len(rows), "metrics": average(rows)} for name, rows in languages.items()
        },
        "mean_judged_at_k": sum(q["judged_at_k"] for q in per_query) / len(per_query) if per_query else None,
        "per_query": per_query,
    }


def dataset_manifest(dataset):
    return {
        "dataset_sha256": dataset.fingerprint,
        "corpus_sha256": dataset.corpus_fingerprint,
        "provenance": dataset.provenance,
        "chunks": len(dataset.chunks),
        "queries": [
            {"query_id": q["query_id"], "split": q["split"], "group_id": dataset.groups[q["query_id"]]}
            for q in dataset.queries
        ],
    }


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def runtime_manifest():
    root = Path(__file__).resolve().parents[1]
    files = [
        "retrieval.py",
        "semantic.py",
        "learning/model.py",
        "learning/corpus.py",
        "learning/evaluate.py",
        "learning/evaluate_corpus.py",
        "learning/train_joint.py",
    ]
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files},
    }


WARNINGS = [
    "每次查询从完整语料产生候选；标签不参与召回。Recall 只针对已标注的相关证据。",
    "未标注保持 null；NDCG/MRR 的 pooled estimate 按零增益计，但不将其变成负例。请同时检查 judged_at_k。",
    "没有已知正例的问题不计入排序宏平均；此脚本不生成答案，不测量拒答或事实支持质量。",
    "来源分组依据正相关证据的 source_group/document_id 及显式 source_groups；整库仍可包含所有来源，属于固定语料、标签隔离评测。",
    "本脚本不自动证明标注正确或模型具有跨语言能力；toy/test_fixture 结果只验证流程。",
]


def resolve_embedding_cache(output: Path, cache_dir, client):
    """An explicit external cache must already be a cache, never an experiment root."""
    if cache_dir is None:
        return output / "embedding_cache"
    if client is None:
        raise ValueError("指定 --cache-dir 需要配置 Embedding")
    if getattr(client, "provenance", {}).get("kind") in {"recorded", "test_fixture"}:
        raise ValueError("离线向量记录不能使用外部共享缓存，请使用独立输出目录")
    cache = Path(cache_dir).resolve()
    if not cache.is_dir():
        raise ValueError("外部 Embedding 缓存目录必须已经存在")
    if any(
        (cache / name).exists()
        for name in (
            "evaluation_report.json",
            "training_report.json",
            "model.json",
            "features.jsonl",
            "corpus.jsonl",
            "queries.jsonl",
            "dataset.json",
            "protocol.json",
        )
    ):
        raise ValueError("缓存目录不能是实验报告或数据集目录")
    if not any(re.fullmatch(r"[a-f0-9]{64}\.json", path.name) and path.is_file() for path in cache.iterdir()):
        raise ValueError("外部缓存目录须包含已有的 Embedding 缓存文件")
    return cache


async def run_evaluation(
    dataset_dir,
    output_dir,
    *,
    client=None,
    ranker_path=None,
    split="test",
    k=10,
    candidate_limit=100,
    rrf_k=60,
    rerank_limit=40,
    cache_dir=None,
):
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("评估 k 必须为 1 至 100")
    dataset = load_corpus_dataset(dataset_dir)
    queries = dataset.select(None if split == "all" else split)
    if not queries:
        raise ValueError("指定划分没有问题")
    model = load_ranker(ranker_path) if ranker_path else None
    policy = retrieval_policy(client, candidate_limit, rrf_k, rerank_limit)
    if model and model.version == 1 and (candidate_limit != 100 or rrf_k != 60):
        raise ValueError("v1 线上召回固定 candidate_limit=100、rrf_k=60，评测必须保持一致")
    if model and model.version == 2 and model.metadata["retrieval"] != policy:
        raise ValueError("评测召回配置与 v2 模型不一致，请采用模型 metadata.retrieval 中的配置")
    output = Path(output_dir)
    embedding_cache = resolve_embedding_cache(output, cache_dir, client)
    output.mkdir(parents=True, exist_ok=False)
    pools, timings = await collect_pools(dataset, queries, client, embedding_cache, policy)
    methods = ["bm25"] + (["vector", "rrf"] if client else []) + (["linear"] if model else [])
    results = {}
    for mode in methods:
        # v1 online hybrid ranking ties its pool size to requested top-k.
        budget = min(200, max(20, 4 * k)) if model and model.version == 1 and client else rerank_limit
        if mode == "linear" and model.version == 1 and client is None:
            # Legacy lexical serving scores all lexical candidates, without RRF truncation.
            from research_agent.retrieval import rank_chunks

            rankings = {
                q["query_id"]: rank_chunks(q["query"], dataset.chunks, limit=k, ranker_path=ranker_path)
                for q in queries
            }
            results[mode] = evaluate_pools(
                dataset, queries, pools, mode, k=k, model=model, rerank_limit=rerank_limit, rankings=rankings
            )
        else:
            results[mode] = evaluate_pools(
                dataset, queries, pools, mode, k=k, model=model, rerank_limit=budget
            )
    if load_corpus_dataset(dataset_dir).fingerprint != dataset.fingerprint:
        raise ValueError("评测期间数据发生变化，结果未定稿")
    report = {
        "schema_version": 1,
        "scope": "full-corpus-retrieval-pooled-judgments",
        **dataset_manifest(dataset),
        "retrieval": policy,
        "embedding_cache_mode": "explicit_shared" if cache_dir is not None else "output_local",
        "embedding_source": getattr(client, "provenance", {"kind": "live_api"})
        if client
        else {"kind": "unconfigured"},
        "results": results,
        "retrieval_seconds_per_query": timings,
        "runtime": runtime_manifest(),
        "ranker_sha256": hashlib.sha256(Path(ranker_path).read_bytes()).hexdigest() if ranker_path else None,
        "linear_policy": {
            "model_version": model.version,
            "features": list(model.feature_names),
            "feature_statistics": "full_corpus"
            if model.version == 2 or client is None
            else "fused_rerank_pool",
            "rerank_limit": (
                rerank_limit if model.version == 2 else min(200, max(20, 4 * k)) if client else None
            ),
        }
        if model
        else None,
        "unavailable_methods": ["vector", "rrf"] if client is None else [],
        "warnings": WARNINGS,
    }
    write_json(output / "evaluation_report.json", report)
    return report


def add_common_arguments(parser):
    parser.add_argument("--dataset", required=True, help="含 corpus/queries/qrels.jsonl 的目录")
    parser.add_argument("--output", required=True, help="尚不存在的输出目录")
    parser.add_argument("--embedding-bundle", help="明确记录来源的离线 vectors.json")
    parser.add_argument("--embedding-url", help="显式启用真实 API，根地址不含 /embeddings")
    parser.add_argument("--embedding-model")
    parser.add_argument("--cache-dir", help="显式复用已存在的 Embedding 缓存目录，不得指向实验报告目录")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--candidate-limit", type=int, default=100)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--rerank-limit", type=int, default=40)


def client_from_args(args):
    if args.embedding_bundle:
        if args.embedding_url or args.embedding_model:
            raise ValueError("离线向量记录和真实 API 配置不能同时使用")
        return RecordedEmbeddingClient(args.embedding_bundle)
    if args.embedding_url or args.embedding_model:
        if not args.embedding_url or not args.embedding_model:
            raise ValueError("真实 Embedding 需要同时提供地址和模型")
        return AsyncEmbeddingClient(
            args.embedding_url, args.embedding_model, os.environ.get("RESEARCH_EMBEDDING_API_KEY", "")
        )
    return None


def main():
    parser = argparse.ArgumentParser(description="真实整库召回与排序评测（不生成回答）")
    add_common_arguments(parser)
    parser.add_argument("--ranker")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    args = parser.parse_args()
    try:
        report = asyncio.run(
            run_evaluation(
                args.dataset,
                args.output,
                client=client_from_args(args),
                ranker_path=args.ranker,
                split=args.split,
                k=args.k,
                candidate_limit=args.candidate_limit,
                rrf_k=args.rrf_k,
                rerank_limit=args.rerank_limit,
                cache_dir=args.cache_dir,
            )
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"整库评测失败：{exc}\n")
    print(
        json.dumps(
            {mode: item["macro_query"] for mode, item in report["results"].items()},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
