"""Conventional ranking metrics for the saved, fixed-candidate QASPER study.

This measures *locations*: any retrieved chunk from an annotated paragraph
counts as a hit for that paragraph. It does not imply the whole evidence was
visible, that unlabelled paragraphs are irrelevant, or that an answer is right.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path


def ranking_metrics(ranked, relevant, ks=(1, 5, 10)):
    if not relevant or len(ranked) != len(set(ranked)):
        raise ValueError("Relevant labels must be nonempty and ranking must not contain duplicates")
    result = {}
    for k in ks:
        hits = [int(item in relevant) for item in ranked[:k]]
        count = sum(hits)
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
        result.update(
            {
                f"hit@{k}": int(count > 0),
                f"recall@{k}": count / len(relevant),
                f"mrr@{k}": next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0.0),
                f"ndcg@{k}": dcg / ideal,
            }
        )
    return result


def deduplicated_paragraph_ranking(chunk_ids, corpus):
    return list(dict.fromkeys(corpus[chunk_id]["paragraph_id"] for chunk_id in chunk_ids))


def clustered_interval(rows, method, metric, *, baseline=None, seed=42, samples=3000):
    groups = defaultdict(list)
    for row in rows:
        value = row["metrics"][method][metric]
        if baseline:
            value -= row["metrics"][baseline][metric]
        groups[row["paper_id"]].append(value)
    papers = sorted(groups)
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        draws = rng.choices(papers, k=len(papers))
        observed = [v for paper in draws for v in groups[paper]]
        values.append(sum(observed) / len(observed))
    values.sort()
    return [values[int((samples - 1) * 0.025)], values[int((samples - 1) * 0.975)]]


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evaluate(corpus_path, query_path, method_paths):
    corpus_rows = read_rows(corpus_path)
    corpus = {row["id"]: row for row in corpus_rows}
    if len(corpus) != len(corpus_rows):
        raise ValueError("Duplicate chunk ID")
    queries = {row["query_id"]: row for row in read_rows(query_path)}
    inputs = {name: read_rows(path) for name, path in method_paths.items()}
    sets = [{row["query_id"] for row in data} for data in inputs.values()]
    if not sets or any(ids != sets[0] for ids in sets) or not sets[0] <= queries.keys():
        raise ValueError("Question sets differ between methods")
    maps = {name: {row["query_id"]: row for row in data} for name, data in inputs.items()}
    if any(len(maps[name]) != len(data) for name, data in inputs.items()):
        raise ValueError("Duplicate question ID")
    rows = []
    for qid in sorted(sets[0]):
        query = queries[qid]
        first = next(iter(maps.values()))[qid]
        if not first["eligible_for_primary_summary"]:
            continue
        relevant = {
            pid for ref in query["reference_sets"] for group in ref["paragraph_alternatives"] for pid in group
        }
        if not relevant:
            raise ValueError("Eligible question has no evidence labels")
        candidate_ids = first["candidate_ids"]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Duplicate candidates")
        orders = {"rrf": candidate_ids}
        for name, data in maps.items():
            item = data[qid]
            if item["candidate_ids"] != candidate_ids or item["paper_id"] != first["paper_id"]:
                raise ValueError("Candidates or papers differ")
            scores = item["scores"]
            if len(scores) != len(candidate_ids) or not all(math.isfinite(v) for v in scores):
                raise ValueError("Invalid scores")
            orders[name] = [
                candidate_ids[i]
                for i in sorted(range(len(scores)), key=lambda i: (-scores[i], candidate_ids[i]))
            ]
        if any(corpus[cid]["document_id"] != first["paper_id"] for cid in candidate_ids):
            raise ValueError("Cross-paper candidates are not part of the given-paper study")
        rows.append(
            {
                "query_id": qid,
                "paper_id": first["paper_id"],
                "gold_paragraphs": sorted(relevant),
                "metrics": {
                    name: ranking_metrics(deduplicated_paragraph_ranking(ids, corpus), relevant)
                    for name, ids in orders.items()
                },
                "complete_context": {
                    "rrf": first["rrf"]["context"]["complete_any"],
                    **{name: data[qid]["reranked"]["context"]["complete_any"] for name, data in maps.items()},
                },
            }
        )
    if not rows:
        raise ValueError("No eligible questions")
    methods = list(rows[0]["metrics"])
    metric_names = list(rows[0]["metrics"][methods[0]])
    summary = {
        name: {
            metric: sum(row["metrics"][name][metric] for row in rows) / len(rows) for metric in metric_names
        }
        for name in methods
    }
    for name in methods:
        summary[name]["complete_context_count"] = sum(row["complete_context"][name] for row in rows)
        summary[name]["complete_context_rate"] = summary[name]["complete_context_count"] / len(rows)
    intervals = {
        name: {
            metric: clustered_interval(rows, name, metric, baseline="rrf")
            for metric in ("hit@5", "recall@5", "mrr@10", "ndcg@10")
        }
        for name in methods
        if name != "rrf"
    }
    finetune_vs_pretrained = {
        metric: {
            "delta": summary["bge_qasper_finetuned"][metric] - summary["bge_pretrained"][metric],
            "paper_cluster_bootstrap_95": clustered_interval(
                rows, "bge_qasper_finetuned", metric, baseline="bge_pretrained"
            ),
        }
        for metric in ("hit@5", "recall@5", "mrr@10", "ndcg@10")
    }
    return {
        "questions": len(rows),
        "papers": len({row["paper_id"] for row in rows}),
        "label": "union of annotated evidence paragraphs; one hit per paragraph after deduplicating chunk ranks",
        "limitations": [
            "Chunk matching a paragraph does not imply full paragraph coverage.",
            "Unannotated passages are not established negatives.",
            "Fixed candidate set and single-paper retrieval.",
            "Previously explored internal data; not an untouched generalization test.",
        ],
        "summary": summary,
        "paired_delta_95_paper_cluster_bootstrap": intervals,
        "finetuned_vs_pretrained": finetune_vs_pretrained,
        "per_query": rows,
    }
