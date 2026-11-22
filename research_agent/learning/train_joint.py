"""CPU pairwise training on actual full-corpus hybrid candidates, model version 2."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

from research_agent.learning.corpus import load_corpus_dataset
from research_agent.learning.evaluate_corpus import (
    WARNINGS,
    add_common_arguments,
    client_from_args,
    collect_pools,
    dataset_manifest,
    evaluate_pools,
    resolve_embedding_cache,
    retrieval_policy,
    runtime_manifest,
    write_json,
)
from research_agent.learning.model import JOINT_FEATURE_NAMES, LinearRanker
from research_agent.semantic import EmbeddingCorpusSnapshot


def training_pairs(dataset, queries, pools, *, seed, rerank_limit, max_pairs_per_query):
    if type(max_pairs_per_query) is not int or not 1 <= max_pairs_per_query <= 10000:
        raise ValueError("max_pairs_per_query 必须为 1 至 10000")
    rng = random.Random(seed)
    matrix, targets, weights, details = [], [], [], []
    for q in queries:
        qid = q["query_id"]
        eligible = pools[qid][:rerank_limit]
        labels = dataset.judgments[qid]
        judged = [r for r in eligible if labels.get(r["id"]) is not None]
        pairs = [(a, b) for a in judged for b in judged if labels[a["id"]] > labels[b["id"]]]
        rng.shuffle(pairs)
        pairs = pairs[:max_pairs_per_query]
        details.append(
            {
                "query_id": qid,
                "retrieved": len(eligible),
                "judged": len(judged),
                "pairs": len(pairs),
                "skipped": not pairs,
            }
        )
        for a, b in pairs:
            difference = [x - y for x, y in zip(a["_features"], b["_features"], strict=True)]
            matrix.extend((difference, [-v for v in difference]))
            targets.extend((1, 0))
            weights.extend((1 / (2 * len(pairs)), 1 / (2 * len(pairs))))
    if not matrix or not any(any(v for v in row) for row in matrix):
        raise ValueError("真实召回候选没有可区分的已标注偏好对；不会注入未召回的正例或把未标注当负例")
    return matrix, targets, weights, details


async def train_joint(
    dataset_dir,
    output_dir,
    *,
    client=None,
    seed=42,
    k=10,
    candidate_limit=100,
    rrf_k=60,
    rerank_limit=40,
    regularizations=(0.1, 1.0, 10.0),
    max_pairs_per_query=512,
    cache_dir=None,
):
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("评估 k 必须为 1 至 100")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed 必须为 0 至 2^32-1 的整数")
    if type(max_pairs_per_query) is not int or not 1 <= max_pairs_per_query <= 10000:
        raise ValueError("max_pairs_per_query 必须为 1 至 10000")
    if not regularizations or any(
        isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0
        for c in regularizations
    ):
        raise ValueError("C 必须为有限正数")
    dataset = load_corpus_dataset(dataset_dir)
    parts = {name: dataset.select(name) for name in ("train", "val", "test")}
    if any(not rows for rows in parts.values()):
        raise ValueError("联合训练必须具有来源隔离的 train、val、test 三个集合")
    policy = retrieval_policy(client, candidate_limit, rrf_k, rerank_limit)
    metadata = {
        "retrieval": policy,
        "dataset_sha256": dataset.fingerprint,
        "training_corpus_sha256": dataset.corpus_fingerprint,
        "seed": seed,
        "algorithm": "pairwise_logistic_joint",
        "provenance": dataset.provenance,
        "embedding_source": getattr(client, "provenance", {"kind": "live_api"})
        if client
        else {"kind": "unconfigured"},
    }
    output = Path(output_dir)
    embedding_cache = resolve_embedding_cache(output, cache_dir, client)
    output.mkdir(parents=True, exist_ok=False)
    snapshot_start = time.perf_counter()
    embedding_snapshot = EmbeddingCorpusSnapshot(dataset.chunks, client, embedding_cache) if client else None
    snapshot_seconds = time.perf_counter() - snapshot_start if client else 0.0
    pools, timings = await collect_pools(
        dataset, parts["train"] + parts["val"], client, embedding_cache, policy, embedding_snapshot
    )
    timings[parts["train"][0]["query_id"]] += snapshot_seconds
    matrix, targets, sample_weights, pair_log = training_pairs(
        dataset,
        parts["train"],
        pools,
        seed=seed,
        rerank_limit=rerank_limit,
        max_pairs_per_query=max_pairs_per_query,
    )
    from sklearn.linear_model import LogisticRegression

    best, candidates = None, []
    for c in sorted(set(regularizations)):
        estimator = LogisticRegression(
            C=c, fit_intercept=False, solver="liblinear", max_iter=2000, random_state=seed
        )
        estimator.fit(matrix, targets, sample_weight=sample_weights)
        if max(estimator.n_iter_) >= 2000:
            raise ValueError("联合排序训练未收敛")
        model = LinearRanker(tuple(float(v) for v in estimator.coef_[0]), metadata=metadata, version=2)
        validation = evaluate_pools(
            dataset, parts["val"], pools, "linear", k=k, model=model, rerank_limit=rerank_limit
        )
        metrics = validation["macro_query"]
        if metrics is None:
            raise ValueError("验证集没有已知相关证据，不能选参数")
        criterion = (metrics[f"ndcg@{k}"], metrics[f"mrr@{k}"], -c)
        candidates.append({"C": c, "validation": metrics})
        if best is None or criterion > best[0]:
            best = (criterion, c, model)
    _, c, selected = best
    model = LinearRanker(selected.weights, metadata={**metadata, "C": c}, version=2)
    # Test labels are not evaluated until selection is complete.
    test_pools, test_timings = await collect_pools(
        dataset, parts["test"], client, embedding_cache, policy, embedding_snapshot
    )
    pools.update(test_pools)
    timings.update(test_timings)
    methods = ["bm25"] + (["vector", "rrf"] if client else []) + ["linear"]
    metrics = {
        split: {
            mode: evaluate_pools(
                dataset,
                queries,
                pools,
                mode,
                k=k,
                model=model if mode == "linear" else None,
                rerank_limit=rerank_limit,
            )
            for mode in methods
        }
        for split, queries in parts.items()
    }
    if load_corpus_dataset(dataset_dir).fingerprint != dataset.fingerprint:
        raise ValueError("训练期间语料或标签发生变化，未保存模型")
    report = {
        "schema_version": 2,
        **dataset_manifest(dataset),
        "retrieval": policy,
        "embedding_cache_mode": "explicit_shared" if cache_dir is not None else "output_local",
        "features": list(JOINT_FEATURE_NAMES),
        "seed": seed,
        "selected_C": c,
        "selection": "validation NDCG then MRR then smaller C; test after selection",
        "training_pairs": len(targets) // 2,
        "pair_log": pair_log,
        "validation_candidates": candidates,
        "metrics": metrics,
        "embedding_source": metadata["embedding_source"],
        "retrieval_seconds_per_query": timings,
        "runtime": runtime_manifest(),
        "warnings": WARNINGS,
    }
    model.save(output / "model.json")
    write_json(output / "training_report.json", report)
    # This trace makes the feature/statistics contract inspectable, without embedding credentials.
    with (output / "features.jsonl").open("w", encoding="utf-8") as stream:
        for qid, pool in sorted(pools.items()):
            for row in pool:
                stream.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "chunk_id": row["id"],
                            "features": row["_features"],
                            "label": dataset.judgments[qid].get(row["id"]),
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
    return report


def main():
    parser = argparse.ArgumentParser(description="CPU 联合特征 pairwise 训练：整库召回、安全模型 v2")
    add_common_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--max-pairs-per-query", type=int, default=512)
    args = parser.parse_args()
    try:
        report = asyncio.run(
            train_joint(
                args.dataset,
                args.output,
                client=client_from_args(args),
                seed=args.seed,
                k=args.k,
                candidate_limit=args.candidate_limit,
                rrf_k=args.rrf_k,
                rerank_limit=args.rerank_limit,
                regularizations=args.c,
                max_pairs_per_query=args.max_pairs_per_query,
                cache_dir=args.cache_dir,
            )
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"联合训练失败：{exc}\n")
    print(
        json.dumps(
            {
                "selected_C": report["selected_C"],
                "test": {mode: value["macro_query"] for mode, value in report["metrics"]["test"].items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
