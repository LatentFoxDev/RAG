"""Paired QASPER dev comparison of two frozen-candidate reranker runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_rerank import fingerprint, paired_summary, read_json, read_rows


def compare(base: Path, tuned: Path, output: Path) -> dict:
    first, second = (read_json(path / "protocol.json") for path in (base, tuned))
    for directory, protocol in ((base, first), (tuned, second)):
        summary = read_json(directory / "summary.json")
        if (
            protocol["partial_debug_only"]
            or protocol["selected_queries"] != protocol["total_queries"]
            or summary["questions"] != protocol["total_queries"]
            or summary["protocol_sha256"] != fingerprint(protocol)
            or summary["per_query_sha256"] != sha256_file(directory / "per-query.jsonl")
        ):
            raise ValueError("必须是完整且协议完整的开发集运行，不能比较调试样本")
    left = {k: v for k, v in first.items() if k != "model"}
    right = {k: v for k, v in second.items() if k != "model"}
    if left != right:
        raise ValueError("两次运行除了模型以外的实验协议不同")
    first_rows, second_rows = (read_rows(path / "per-query.jsonl") for path in (base, tuned))
    first_map, second_map = ({r["query_id"]: r for r in rows} for rows in (first_rows, second_rows))
    if (
        len(first_map) != len(first_rows)
        or len(second_map) != len(second_rows)
        or set(first_map) != set(second_map)
        or len(first_map) != first["total_queries"]
        or fingerprint(sorted(first_map)) != first["query_ids_sha256"]
    ):
        raise ValueError("逐题结果不完整、重复或不一致")
    for qid in first_map:
        a, b = first_map[qid], second_map[qid]
        if (
            any(
                a[key] != b[key]
                for key in (
                    "paper_id",
                    "candidate_ids_sha256",
                    "candidate_count",
                    "paragraph_eligible",
                    "highlight_eligible",
                )
            )
            or a["methods"]["rrf_top8"] != b["methods"]["rrf_top8"]
        ):
            raise ValueError("逐题固定候选、评估资格或 RRF 基线发生变化")
    comparisons = {}
    for metric, eligibility in (("paragraph", "paragraph_eligible"), ("highlight", "highlight_eligible")):
        for method in ("ce_top8", "ce_fill", "lexical_mmr", "paragraph_bundle"):
            adapted = []
            for qid in sorted(first_map):
                a, b = first_map[qid], second_map[qid]
                adapted.append(
                    dict(
                        paper_id=a["paper_id"],
                        eligible_for_primary_summary=a[eligibility],
                        bm25={"context": a["methods"][method][metric], **a["methods"][method]},
                        cross_encoder={"context": b["methods"][method][metric], **b["methods"][method]},
                    )
                )
            comparisons[f"{metric}_{method}"] = (
                paired_summary(adapted)
                if any(row["eligible_for_primary_summary"] for row in adapted)
                else None
            )
    result = dict(
        scope="QASPER dev; same single-paper hybrid candidate pool, two reranker checkpoints",
        base_model=first["model"],
        tuned_model=second["model"],
        questions=len(first_map),
        comparisons=comparisons,
        caveats=["开发集配对比较，不是未触碰的最终测试，也不是中文或多模态表现。"],
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="比较同一冻结候选下的两个重排 checkpoint")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.base, args.tuned, args.output)
    print(json.dumps({"questions": result["questions"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
