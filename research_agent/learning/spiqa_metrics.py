"""Metrics for fixed SPIQA candidates with one non-exhaustive reference figure."""

from __future__ import annotations

import math
import random
from collections import defaultdict


def measure(row: dict, scores: list[float]) -> dict:
    candidates = row["candidates"]
    if len(scores) != len(candidates) or any(
        isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
        for score in scores
    ):
        raise ValueError("SPIQA 候选分数数量或数值无效")
    identifiers = [item["figure"] for item in candidates]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("同一问题的候选图片重复")
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    ranked = [identifiers[index] for index in order]
    original_rank = identifiers.index(row["reference"]) + 1 if row["reference"] in identifiers else None
    rank = ranked.index(row["reference"]) + 1 if row["reference"] in ranked else None
    return {
        "question_id": row["question_id"],
        "paper_id": row["paper_id"],
        "reference": row["reference"],
        "candidate_ids": identifiers,
        "retrieval_rank": original_rank,
        "ranking": ranked,
        "scores": scores,
        "annotated_rank": rank,
        "candidate_hit": original_rank is not None,
        "hit_at_1": int(rank == 1),
        "mrr_at_5": 1.0 / rank if rank else 0.0,
        "ndcg_at_5": 1.0 / math.log2(rank + 1) if rank else 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("没有可评估的 SPIQA 问题")
    eligible = [row for row in rows if row["candidate_hit"]]
    result = {
        "questions": len(rows),
        "papers": len({row["paper_id"] for row in rows}),
        "candidate_hits": len(eligible),
        "candidate_recall_at_5": len(eligible) / len(rows),
        "hit_at_1": sum(row["hit_at_1"] for row in rows) / len(rows),
        "mrr_at_5": sum(row["mrr_at_5"] for row in rows) / len(rows),
        "ndcg_at_5": sum(row["ndcg_at_5"] for row in rows) / len(rows),
    }
    result["conditional_hit_at_1"] = (
        sum(row["hit_at_1"] for row in eligible) / len(eligible) if eligible else None
    )
    return result


def paired_paper_bootstrap(
    base: list[dict], other: list[dict], *, metric="ndcg_at_5", seed=42, samples=2000
) -> dict:
    original, compared = ({row["question_id"]: row for row in rows} for rows in (base, other))
    if len(original) != len(base) or len(compared) != len(other) or set(original) != set(compared):
        raise ValueError("两种方法的问题集合不一致")
    groups = defaultdict(list)
    for qid, left in original.items():
        right = compared[qid]
        if (
            left["paper_id"] != right["paper_id"]
            or left["candidate_ids"] != right["candidate_ids"]
            or left["reference"] != right["reference"]
        ):
            raise ValueError("两种方法的候选或来源不一致")
        groups[left["paper_id"]].append(float(right[metric]) - float(left[metric]))
    paper_means = [sum(values) / len(values) for _, values in sorted(groups.items())]
    if not paper_means:
        raise ValueError("没有配对论文")
    rng = random.Random(seed)
    estimates = sorted(
        sum(rng.choice(paper_means) for _ in paper_means) / len(paper_means) for _ in range(samples)
    )
    return {
        "metric": metric,
        "papers": len(paper_means),
        "seed": seed,
        "samples": samples,
        "mean_paper_difference": sum(paper_means) / len(paper_means),
        "bootstrap_95_percentile": [
            estimates[int(samples * 0.025)],
            estimates[min(samples - 1, int(samples * 0.975))],
        ],
    }
