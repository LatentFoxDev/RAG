"""Macro query metrics on the supplied candidate pools, not corpus-wide recall."""

from __future__ import annotations

import math

from research_agent.learning.data import Example, query_groups
from research_agent.learning.model import LinearRanker
from research_agent.retrieval import feature_rows


def ranking_metrics(labels: list[float], ordered_indices: list[int], k: int = 10) -> dict:
    if type(k) is not int or k < 1:
        raise ValueError("评估 k 必须是正整数")
    if len(set(ordered_indices)) != len(ordered_indices) or any(
        i < 0 or i >= len(labels) for i in ordered_indices
    ):
        raise ValueError("排名索引无效")
    predicted = [labels[index] for index in ordered_indices[:k]]
    ideal = sorted(labels, reverse=True)[:k]

    def dcg(values):
        return sum((2**value - 1) / math.log2(index + 2) for index, value in enumerate(values))

    ideal_dcg = dcg(ideal)
    relevant = sum(value > 0 for value in labels)
    return {
        f"ndcg@{k}": dcg(predicted) / ideal_dcg if ideal_dcg else 0.0,
        f"mrr@{k}": next((1.0 / (index + 1) for index, value in enumerate(predicted) if value > 0), 0.0),
        f"recall@{k}": sum(value > 0 for value in predicted) / relevant if relevant else 0.0,
    }


def evaluate(rows: list[Example], model: LinearRanker | None = None, k: int = 10) -> dict:
    """Use the same lexical candidate eligibility as online rank_chunks."""
    metrics = []
    for group in query_groups(rows):
        baseline, features = feature_rows(group[0].query, [row.chunk() for row in group])
        scores = [model.score(row) for row in features] if model else baseline
        order = sorted(
            (i for i, score in enumerate(baseline) if score > 0),
            key=lambda i: (-scores[i], group[i].id),
        )
        metrics.append(ranking_metrics([row.label for row in group], order, k))
    if not metrics:
        raise ValueError("评估集为空")
    return {
        "queries": len(metrics),
        **{key: sum(metric[key] for metric in metrics) / len(metrics) for key in metrics[0]},
    }
