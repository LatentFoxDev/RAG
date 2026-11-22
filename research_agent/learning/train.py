"""Pairwise logistic regression on small CPU features, exported without pickle."""

from __future__ import annotations

import importlib.metadata
import json
import math
import random
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.data import (
    Example,
    dataset_digest,
    load_examples,
    overlap_warnings,
    query_groups,
    split_examples,
    split_manifest,
)
from research_agent.learning.evaluate import evaluate
from research_agent.learning.model import FEATURE_NAMES, LinearRanker
from research_agent.retrieval import feature_rows


def pair_features(rows: list[Example], seed: int, max_pairs_per_query: int = 512) -> tuple[list, list]:
    if type(max_pairs_per_query) is not int or max_pairs_per_query < 1:
        raise ValueError("max_pairs_per_query 必须是正整数")
    rng = random.Random(seed)
    matrix, targets = [], []
    for group in query_groups(rows):
        _, features = feature_rows(group[0].query, [row.chunk() for row in group])
        pairs = [
            (left, right)
            for left in range(len(group))
            for right in range(left + 1, len(group))
            if group[left].label != group[right].label
        ]
        rng.shuffle(pairs)
        for left, right in pairs[:max_pairs_per_query]:
            if group[left].label < group[right].label:
                left, right = right, left
            difference = [a - b for a, b in zip(features[left], features[right], strict=True)]
            matrix.extend((difference, [-value for value in difference]))
            targets.extend((1, 0))
    if not matrix or not any(any(value != 0 for value in row) for row in matrix):
        raise ValueError("训练集没有可区分的偏好特征；请增加有差异的正负候选")
    return matrix, targets


def train_ranker(
    data_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    k: int = 10,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
    regularizations: tuple[float, ...] = (0.1, 1.0, 10.0),
    max_pairs_per_query: int = 512,
) -> dict:
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("评估 k 必须是 1 至 100 的整数")
    if not regularizations or any(not math.isfinite(c) or c <= 0 for c in regularizations):
        raise ValueError("正则化 C 必须是有限正数")
    output = Path(output_dir)
    if output.exists():
        raise ValueError("训练输出目录已存在，请使用新目录以保留已有模型和记录")
    dataset_hash = dataset_digest(data_path)
    examples = load_examples(data_path)
    parts = split_examples(examples, seed, val_fraction, test_fraction)
    matrix, targets = pair_features(parts["train"], seed, max_pairs_per_query)
    # The server and JSON model loader do not need sklearn. Import only for fit.
    from sklearn.linear_model import LogisticRegression

    candidates = []
    selected = None
    for c_value in sorted(set(regularizations)):
        estimator = LogisticRegression(
            C=c_value, fit_intercept=False, solver="liblinear", max_iter=2000, random_state=seed
        )
        estimator.fit(matrix, targets)
        if max(estimator.n_iter_) >= 2000:
            raise ValueError("排序训练未收敛，请检查标注和特征规模")
        model = LinearRanker(tuple(float(value) for value in estimator.coef_[0]))
        validation = evaluate(parts["val"], model, k)
        candidates.append({"C": c_value, "validation": validation})
        # Choose only using validation; deterministic smaller C on metric ties.
        criterion = (validation[f"ndcg@{k}"], validation[f"mrr@{k}"], -c_value)
        if selected is None or criterion > selected[0]:
            selected = (criterion, c_value, model)
    _, best_c, best_model = selected
    if dataset_digest(data_path) != dataset_hash:
        raise ValueError("训练期间数据文件发生变化，请用固定数据快照重新运行")
    created_at = datetime.now(UTC).isoformat()
    metadata = {
        "algorithm": "pairwise_logistic_regression",
        "seed": seed,
        "C": best_c,
        "dataset_sha256": dataset_hash,
        "created_at": created_at,
        "toy": any((row.metadata or {}).get("toy") for row in examples),
    }
    model = LinearRanker(best_model.weights, 0.0, metadata)
    report = {
        "schema_version": 1,
        "created_at": created_at,
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "features": list(FEATURE_NAMES),
        "selected_C": best_c,
        "training_pairs": len(targets) // 2,
        "max_pairs_per_query": max_pairs_per_query,
        "split_method": "normalized_query_and_query_id_grouped",
        "splits": split_manifest(parts),
        "validation_candidates": candidates,
        "selection": "validation NDCG, then MRR; test is evaluated only after selection",
        "metrics_scope": "macro query metrics within labelled candidate pools; lexical overlap required",
        "metrics": {
            name: {"bm25": evaluate(rows, k=k), "linear": evaluate(rows, model, k)}
            for name, rows in parts.items()
        },
        "warnings": overlap_warnings(parts),
        "versions": {"scikit-learn": importlib.metadata.version("scikit-learn")},
    }
    output.mkdir(parents=True, exist_ok=False)
    model.save(output / "model.json")
    (output / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report
