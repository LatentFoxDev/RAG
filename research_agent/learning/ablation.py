"""Fixed-candidate pairwise ranker feature ablation; research reports only.

Different masks change only the reranker's features, never the candidate pool.
Every variant is independently trained and selected on validation before the
test candidate pool or its metrics are accessed. No deployable model is saved.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from pathlib import Path

from research_agent.learning.corpus import canonical_hash, load_corpus_dataset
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
from research_agent.learning.train_joint import training_pairs
from research_agent.semantic import EmbeddingCorpusSnapshot

MASKS = {
    "full": (),
    # rrf_score contains the semantic reciprocal rank and must also be removed.
    "without_semantic": ("semantic_cosine", "has_semantic", "semantic_rr", "semantic_hit", "rrf_score"),
    "without_rank": ("bm25_rr", "semantic_rr", "rrf_score", "bm25_hit", "semantic_hit"),
}


def fit_variant(dataset, parts, pools, matrix, targets, weights, policy, mask, cs, seed, k, limit):
    from sklearn.linear_model import LogisticRegression

    indices = [i for i, name in enumerate(JOINT_FEATURE_NAMES) if name not in mask]
    reduced = [[row[i] for i in indices] for row in matrix]
    if not any(any(value for value in row) for row in reduced):
        raise ValueError("消融后训练偏好对的所有特征均为零，无法作有效比较")
    best = None
    candidates = []
    for c in sorted(set(cs)):
        estimator = LogisticRegression(
            C=c, fit_intercept=False, solver="liblinear", max_iter=2000, random_state=seed
        )
        estimator.fit(reduced, targets, sample_weight=weights)
        if max(estimator.n_iter_) >= 2000:
            raise ValueError("消融排序器未收敛")
        full = [0.0] * len(JOINT_FEATURE_NAMES)
        for i, coefficient in zip(indices, estimator.coef_[0], strict=True):
            full[i] = float(coefficient)
        model = LinearRanker(tuple(full), metadata={"retrieval": policy}, version=2)
        validation = evaluate_pools(
            dataset, parts["val"], pools, "linear", k=k, model=model, rerank_limit=limit
        )
        metrics = validation["macro_query"]
        if metrics is None:
            raise ValueError("验证集没有已知相关证据，不能选参数")
        score = (metrics[f"ndcg@{k}"], metrics[f"mrr@{k}"], -c)
        candidates.append({"C": c, "validation": metrics})
        if best is None or score > best[0]:
            best = (score, c, model, validation)
    return best[1], best[2], best[3], candidates


async def run_ablation(
    dataset_dir,
    output_dir,
    *,
    client,
    seed=42,
    k=10,
    candidate_limit=100,
    rrf_k=60,
    rerank_limit=40,
    cs=(0.1, 1.0, 10.0),
    max_pairs=512,
    cache_dir=None,
):
    if client is None:
        raise ValueError("特征消融需要真实或明确记录来源的 Embedding；缺失语义时不可比较")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed 必须为 0 至 2^32-1 的整数")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k 必须为 1 至 100")
    if not cs or any(
        isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0 for c in cs
    ):
        raise ValueError("C 必须为有限正数")
    dataset = load_corpus_dataset(dataset_dir)
    parts = {name: dataset.select(name) for name in ("train", "val", "test")}
    if any(not rows for rows in parts.values()):
        raise ValueError("必须具有来源隔离的 train、val、test 三个集合")
    policy = retrieval_policy(client, candidate_limit, rrf_k, rerank_limit)
    output = Path(output_dir)
    cache = resolve_embedding_cache(output, cache_dir, client)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = EmbeddingCorpusSnapshot(dataset.chunks, client, cache)
    pools, _ = await collect_pools(dataset, parts["train"] + parts["val"], client, cache, policy, snapshot)
    matrix, targets, sample_weights, pair_log = training_pairs(
        dataset, parts["train"], pools, seed=seed, rerank_limit=rerank_limit, max_pairs_per_query=max_pairs
    )
    selected = {}
    # Freeze every variant and its hyperparameter before collecting test pools.
    for name, mask in MASKS.items():
        c, model, validation, candidates = fit_variant(
            dataset, parts, pools, matrix, targets, sample_weights, policy, mask, cs, seed, k, rerank_limit
        )
        selected[name] = (c, model, validation, candidates)
    test_pools, _ = await collect_pools(dataset, parts["test"], client, cache, policy, snapshot)
    variants = {}
    for name, (c, model, validation, candidates) in selected.items():
        variants[name] = {
            "removed_features": list(MASKS[name]),
            "retained_features": [feature for feature in JOINT_FEATURE_NAMES if feature not in MASKS[name]],
            "selected_C": c,
            "validation_candidates": candidates,
            "validation": validation,
            "test": evaluate_pools(
                dataset, parts["test"], test_pools, "linear", k=k, model=model, rerank_limit=rerank_limit
            ),
        }
    if load_corpus_dataset(dataset_dir).fingerprint != dataset.fingerprint:
        raise ValueError("实验期间语料或标签发生变化，结果未定稿")
    report = {
        "schema_version": 1,
        "scope": "full-corpus-retrieval-pooled-judgments",
        "experiment": "fixed_hybrid_candidate_reranker_feature_ablation",
        **dataset_manifest(dataset),
        "retrieval": policy,
        "seed": seed,
        "k": k,
        "max_pairs_per_query": max_pairs,
        "training_pairs": len(targets) // 2,
        "pair_log": pair_log,
        "selection": "each variant: validation NDCG then MRR then smaller C; test after all selections",
        "embedding_source": getattr(client, "provenance", {"kind": "live_api"}),
        "variants": variants,
        # Compatible with compare_bootstrap, restricted to the frozen test split.
        "results": {name: result["test"] for name, result in variants.items()},
        "test_candidate_pools": {
            q["query_id"]: [row["id"] for row in test_pools[q["query_id"]]] for q in parts["test"]
        },
        "runtime": runtime_manifest(),
        "ablation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "warnings": WARNINGS
        + [
            "各组共享 BM25+向量融合候选，仅比较重排特征；去语义不是关闭向量召回。",
            "去语义同时去除含语义排名的 RRF 分数，避免特征泄漏；去排名保留语义相似度。",
            "所有权重仅用于本次实验、不输出在线模型。toy 或 test_fixture 不能证明效果提升。",
            "实验需先冻结配置与测试集；不要观察测试结果反复调整消融方案。",
        ],
    }
    report["test_candidate_pools_sha256"] = canonical_hash(report["test_candidate_pools"])
    write_json(output / "ablation_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="固定候选的联合排序特征消融（只输出实验报告）")
    add_common_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--max-pairs-per-query", type=int, default=512)
    args = parser.parse_args()
    try:
        report = asyncio.run(
            run_ablation(
                args.dataset,
                args.output,
                client=client_from_args(args),
                seed=args.seed,
                k=args.k,
                candidate_limit=args.candidate_limit,
                rrf_k=args.rrf_k,
                rerank_limit=args.rerank_limit,
                cs=args.c,
                max_pairs=args.max_pairs_per_query,
                cache_dir=args.cache_dir,
            )
        )
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"消融实验失败：{exc}\n")
    print(
        json.dumps(
            {name: row["test"]["macro_query"] for name, row in report["variants"].items()},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
