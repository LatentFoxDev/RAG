"""Evaluate frozen external candidates with a local text CrossEncoder."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .epoch_validation import predict_raw
from .qasper_hybrid_ce_study import model_identity, sha256_file


def measure(row: dict, scores: list[float]) -> dict:
    ids, relevant = row["candidate_ids"], set(row["positive_ids"])
    if (
        len(ids) != len(scores)
        or len(set(ids)) != len(ids)
        or not relevant
        or any(not math.isfinite(x) for x in scores)
    ):
        raise ValueError("外部候选、标注或分数不合法")
    ranked = [ids[index] for index in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))]
    ranks = [index + 1 for index, cid in enumerate(ranked[:10]) if cid in relevant]
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), len(ids), 10) + 1))
    return {
        "query_id": row["query_id"],
        "group_id": row["group_id"],
        "candidate_ids": ids,
        "positive_ids": sorted(relevant),
        "scores": scores,
        "ranking": ranked,
        "ndcg_at_10": dcg / ideal,
        "mrr_at_10": 1 / min(ranks) if ranks else 0.0,
        "recall_at_10": len(ranks) / len(relevant),
    }


def summary(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("外部评估问题为空")
    return {
        "queries": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        **{
            name: sum(row[name] for row in rows) / len(rows)
            for name in ("ndcg_at_10", "mrr_at_10", "recall_at_10")
        },
    }


def run(args):
    import torch.distributed as dist
    from sentence_transformers import CrossEncoder

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("本次外部探索评估要求四张 GPU")
    reference = json.loads((args.reference / "protocol.json").read_text(encoding="utf-8"))
    source = args.reference / "candidates.jsonl"
    if sha256_file(source) != reference["candidate_sha256"]:
        raise ValueError("外部固定候选哈希不一致")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != reference["queries"] or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("外部问题不完整")
    for row in rows:
        if [item["id"] for item in row["candidates"]] != row["candidate_ids"]:
            raise ValueError("外部候选文本与固定 ID 顺序不一致")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    barrier()
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=512,
        device=f"cuda:{local}",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    started = time.perf_counter()
    local_rows = []
    for i in range(rank, len(rows), world):
        row = rows[i]
        pairs = [(row["query"], item["title"] + "\n" + item["text"]) for item in row["candidates"]]
        scores = predict_raw(model, pairs, args.batch_size)
        local_rows.append(measure(row, scores))
    gathered = [None] * world
    dist.all_gather_object(gathered, local_rows)
    flattened = [item for group in gathered for item in group]
    results = {row["query_id"]: row for row in flattened}
    if len(results) != len(flattened) or set(results) != {row["query_id"] for row in rows}:
        raise ValueError("分布式外部评估结果缺题或重复")
    if rank == 0:
        ordered = [results[row["query_id"]] for row in rows]
        reference_order = [
            measure(row, [-float(i) for i in range(len(row["candidate_ids"]))]) for row in rows
        ]
        path = args.output / "per-query.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in ordered:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        report = {
            "scope": reference["source"],
            "candidate_source": reference["candidate_source"],
            "reference_limitations": reference.get("limitations", []),
            "model": model_identity(args.model),
            "reference_sha256": sha256_file(source),
            "per_query_sha256": sha256_file(path),
            "reference_order": summary(reference_order),
            "reranked": summary(ordered),
            "seconds": round(time.perf_counter() - started, 3),
        }
        (args.output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {"reference_order": report["reference_order"], "reranked": report["reranked"]},
                ensure_ascii=False,
            ),
            flush=True,
        )
    barrier()
    shutdown()


def compare(before: Path, after: Path, output: Path) -> dict:
    def read(path):
        info = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        source = path / "per-query.jsonl"
        if sha256_file(source) != info["per_query_sha256"]:
            raise ValueError("外部逐题结果哈希不一致")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
        if summary(rows) != info["reranked"] or len({r["query_id"] for r in rows}) != len(rows):
            raise ValueError("外部汇总或问题集合不一致")
        return info, {row["query_id"]: row for row in rows}

    left_info, left = read(before)
    right_info, right = read(after)
    if left_info["reference_sha256"] != right_info["reference_sha256"] or set(left) != set(right):
        raise ValueError("外部固定候选不同")
    results = {}
    for metric in ("ndcg_at_10", "mrr_at_10", "recall_at_10"):
        groups = defaultdict(list)
        for qid in sorted(left):
            a, b = left[qid], right[qid]
            if any(a[key] != b[key] for key in ("group_id", "candidate_ids", "positive_ids")):
                raise ValueError("外部逐题候选或标注不同")
            groups[a["group_id"]].append(b[metric] - a[metric])
        values = [sum(group) / len(group) for _, group in sorted(groups.items())]
        rng = random.Random(42)
        samples = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(2000))
        results[metric] = {
            "mean_group_difference": sum(values) / len(values),
            "bootstrap_95_percentile": [samples[50], samples[1950]],
            "groups": len(values),
        }
    report = {
        "scope": left_info["scope"],
        "before": left_info["model"],
        "after": right_info["model"],
        "comparisons": results,
        "limitation": "按来源相关性标签计分；组间独立性、近重复和预训练重叠未充分排除，区间不是确认性结论。",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    evaluate = subs.add_parser("evaluate")
    for name in ("reference", "model", "output"):
        evaluate.add_argument(f"--{name}", required=True, type=Path)
    evaluate.add_argument("--batch-size", type=int, default=2)
    comparison = subs.add_parser("compare")
    for name in ("before", "after", "output"):
        comparison.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        print(json.dumps(compare(args.before, args.after, args.output), ensure_ascii=False), flush=True)
    elif args.batch_size < 1:
        parser.error("batch-size 必须为正数")
    else:
        run(args)


if __name__ == "__main__":
    main()
