"""Post-hoc relevance evaluation of frozen same-candidate NF4/BF16 scores.

No GPU or model calls. Question-level bootstrap is conditional on two textbooks;
the 48-question sample was selected after earlier results had been inspected.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import research_agent.learning.multimodal_rerank_ablation as metrics_module
from research_agent.learning.multimodal_rerank_ablation import ranked_metrics
from research_agent.learning.scientific_precision_diagnostic_v2 import NF4_ATOL, check, validate_saved
from research_agent.learning.scientific_window_eval import digest, read, read_rows, write

BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 20261105
METRICS = ("hit@5", "recall@20", "ndcg@5")


def compare_one(plan_row, saved, query):
    validate_saved(plan_row, saved)
    if plan_row["query_id"] != query["query_id"] or plan_row["query"] != query["query"]:
        raise ValueError("Frozen question and qrels source do not match")
    gold = query.get("gold")
    if not isinstance(gold, dict) or not gold or any(type(v) is not int or v not in (1, 2) for v in gold.values()):
        raise ValueError("Invalid graded page qrels")
    result = {}
    for name in ("nf4", "bf16"):
        rank = saved[f"ranking_{name}_20"]
        at5 = ranked_metrics(rank, gold, 5)
        at20 = ranked_metrics(rank, gold, 20)
        result[name] = {"hit@5": at5["hit"], "recall@20": at20["recall"], "ndcg@5": at5["ndcg"]}
    return {"query_id": plan_row["query_id"], "source_documents": query.get("source_documents", []),
            "metrics": result,
            "difference_bf16_minus_nf4": {k: result["bf16"][k] - result["nf4"][k] for k in METRICS}}


def summarize_records(records, seed=BOOTSTRAP_SEED, samples=BOOTSTRAPS):
    if not records or len({row["query_id"] for row in records}) != len(records):
        raise ValueError("Records empty or duplicate query IDs")
    rng = np.random.default_rng(seed)
    # One resampling index matrix is shared across paired metrics.
    indexes = rng.integers(0, len(records), size=(samples, len(records)))
    result = {}
    for metric in METRICS:
        left = np.asarray([r["metrics"]["nf4"][metric] for r in records], dtype=float)
        right = np.asarray([r["metrics"]["bf16"][metric] for r in records], dtype=float)
        delta = right - left
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite result")
        boot = delta[indexes].mean(axis=1)
        result[metric] = {"nf4": float(left.mean()), "bf16": float(right.mean()),
                          "difference_bf16_minus_nf4": float(delta.mean()),
                          "paired_question_bootstrap_95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                          "improved_questions": int((delta > 0).sum()),
                          "unchanged_questions": int((delta == 0).sum()),
                          "worsened_questions": int((delta < 0).sum())}
    return result


def validate_recheck(output, plan):
    marker = read(output / "nf4-repro.json")
    if marker.get("status") != "passed" or marker.get("protocol_sha256") != digest(output / "protocol.json"):
        raise ValueError("Missing or mismatched NF4 verification")
    by_key = {(q["query_id"], c["id"]): c["nf4_score"] for q in plan[:3] for c in q["candidates"][:2]}
    items = marker.get("samples", [])
    if len(items) != len(by_key) or len({(x["query_id"], x["id"]) for x in items}) != len(by_key):
        raise ValueError("NF4 verification pairs incomplete")
    diffs = []
    for item in items:
        key = (item["query_id"], item["id"])
        if key not in by_key or item["old"] != by_key[key] or not math.isfinite(item["new"]):
            raise ValueError("NF4 verification does not match frozen plan")
        difference = abs(item["new"] - item["old"])
        if not math.isclose(difference, item["absolute_difference"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("Invalid NF4 verification difference")
        diffs.append(difference)
    if max(diffs) > NF4_ATOL or not math.isclose(marker["max_abs_difference"], max(diffs), rel_tol=0, abs_tol=1e-12):
        raise ValueError("NF4 verification exceeded tolerance")


def run(args):
    protocol, plan = check(args)
    if len(plan) != 48 or len({r["query_id"] for r in plan}) != 48:
        raise ValueError("Expected 48 unique questions")
    validate_recheck(args.output, plan)
    query_rows = read(args.source / "queries.json")
    queries = {r["query_id"]: r for r in query_rows}
    if len(query_rows) != 215 or len(queries) != len(query_rows):
        raise ValueError("Unexpected source question coverage or duplicate IDs")
    scores = {}
    score_files = []
    for shard in range(args.shards):
        path = args.output / f"bf16-scores-{shard}.jsonl"
        score_files.append(path)
        chunk = read_rows(path)
        if set(scores) & set(chunk) or any(qid % args.shards != shard for qid in chunk):
            raise ValueError("Duplicate or incorrectly assigned score shard")
        scores.update(chunk)
    if set(scores) != {r["query_id"] for r in plan}:
        raise ValueError("BF16 scores do not cover the frozen sample")
    records = [compare_one(row, scores[row["query_id"]], queries[row["query_id"]]) for row in plan]
    summary = {"questions": len(records), "metrics": summarize_records(records),
               "bootstrap": {"unit": "question, paired", "draws": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
               "limitations": ["post-hoc 48-question sample from two previously examined English textbooks",
                               "question-level intervals are conditional on these books, not document generalization",
                               "unjudged pages receive zero for graded metrics but are not verified irrelevant",
                               "multiple metrics are exploratory and not adjusted for multiple comparisons",
                               "retrieval metrics do not evaluate answer correctness or citation grounding"]}
    args.evaluation.mkdir(parents=True, exist_ok=False)
    evaluation_protocol = {"purpose": "same-candidate paired BF16 vs NF4 relevance evaluation",
                           "selection": "fixed precision-diagnostic plan, qrels first accessed at evaluation",
                           "precision_protocol_sha256": digest(args.output / "protocol.json"),
                           "plan_sha256": digest(args.output / "plan.json"),
                           "nf4_recheck_sha256": digest(args.output / "nf4-repro.json"),
                           "score_files_sha256": {p.name: digest(p) for p in score_files},
                           "qrels_file_sha256": digest(args.source / "queries.json"),
                           "scoring_script_sha256": protocol["script_sha256"],
                           "metrics_implementation_sha256": digest(Path(metrics_module.__file__)),
                           "evaluation_script_sha256": digest(Path(__file__)),
                           "metrics": list(METRICS), "bootstrap_seed": BOOTSTRAP_SEED,
                           "bootstrap_draws": BOOTSTRAPS, "scope": summary["limitations"]}
    write(args.evaluation / "protocol.json", evaluation_protocol)
    with (args.evaluation / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write(args.evaluation / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "window", "output", "qwen", "evaluation"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("Invalid shard count")
    run(args)


if __name__ == "__main__":
    main()
