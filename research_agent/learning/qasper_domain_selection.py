"""Test label-free evidence selection on already scored paper-heldout QASPER candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qasper_diagnose import LocalTokenizer, coverage
from .qasper_highlights import highlight_coverage, highlight_references
from .qasper_hybrid_ce_study import sha256_file
from .qasper_rerank import load_bundle, paired_summary
from .qasper_select import METHODS, select_evidence


def evaluate(bundle: Path, dataset: Path, evaluation: Path, tokenizer_json: Path, output: Path) -> dict:
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset)
    if summary["split"] != "train":
        raise ValueError("此评估只适用于训练集内部按论文留出的候选")
    evaluation_summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    source_rows = evaluation / "per-query.jsonl"
    if evaluation_summary["per_query_sha256"] != sha256_file(source_rows):
        raise ValueError("模型评分结果校验失败")
    rows = [json.loads(line) for line in source_rows.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != evaluation_summary["questions"] or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("模型评分结果不完整或存在重复")
    query_map = {query["query_id"]: query for query in queries}
    tokenizer = LocalTokenizer(tokenizer_json, 128)
    if tokenizer.identity != summary["policy"]["tokenizer"]:
        raise ValueError("上下文预算 tokenizer 不一致")
    qasper = json.loads((dataset / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    qas = {qa["question_id"]: qa for paper in qasper.values() for qa in paper["qas"]}
    evaluated = []
    for row in rows:
        query = query_map[row["query_id"]]
        if query["paper_id"] != row["paper_id"] or len(row["candidate_ids"]) != len(row["scores"]):
            raise ValueError("候选来源或分数不一致")
        chunks = [corpus[cid] for cid in row["candidate_ids"]]
        ranking = sorted(
            (
                {"chunk_id": cid, "score": score}
                for cid, score in zip(row["candidate_ids"], row["scores"], strict=True)
            ),
            key=lambda item: (-item["score"], item["chunk_id"]),
        )
        # All choices are made before reference evidence is accessed.
        chosen = {
            method: select_evidence(
                chunks, ranking, method, summary["policy"]["context_budget"], 8, tokenizer.count
            )
            for method in METHODS
        }
        if chosen["ce_top8"]["selected_ids"] != row["reranked"]["selected_ids"]:
            raise ValueError("独立选择器不能复现原有重排上下文")
        refs = query["reference_sets"]
        h_refs, _ = highlight_references(qas[row["query_id"]], refs, paragraphs[row["paper_id"]])
        if bool(h_refs) != row["highlight_eligible"]:
            raise ValueError("高亮证据评估资格不一致")
        methods = {}
        for method, selection in chosen.items():
            selected = [corpus[cid] for cid in selection["selected_ids"]]
            methods[method] = {
                **selection,
                "paragraph": coverage(refs, selected, paragraphs[row["paper_id"]]),
                "highlight": highlight_coverage(h_refs, selected, paragraphs[row["paper_id"]])
                if h_refs
                else None,
            }
        if (
            methods["ce_top8"]["paragraph"] != row["reranked"]["context"]
            or methods["ce_top8"]["highlight"] != row["reranked"]["highlight"]
        ):
            raise ValueError("独立选择器不能复现原有证据覆盖")
        evaluated.append(
            {
                "query_id": row["query_id"],
                "paper_id": row["paper_id"],
                "highlight_eligible": bool(h_refs),
                "methods": methods,
            }
        )
    comparisons = {}
    for metric in ("paragraph", "highlight"):
        for method in METHODS[1:]:
            adapted = []
            for row in evaluated:
                if metric == "highlight" and not row["highlight_eligible"]:
                    continue
                left, right = row["methods"]["ce_top8"], row["methods"][method]
                adapted.append(
                    {
                        "paper_id": row["paper_id"],
                        "eligible_for_primary_summary": True,
                        "bm25": {**left, "context": left[metric]},
                        "cross_encoder": {**right, "context": right[metric]},
                    }
                )
            if adapted:
                comparisons[f"{metric}_{method}"] = paired_summary(adapted)
    result = {
        "scope": "paper-heldout subset of official QASPER train; no label access during selection",
        "model": evaluation_summary["model"],
        "questions": len(evaluated),
        "reference_candidates_sha256": evaluation_summary["reference_candidates_sha256"],
        "comparisons": comparisons,
        "limitation": "同段成组可能偏好整段覆盖指标；高亮指标和实际预算须同时报告。",
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in evaluated:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result["per_query_sha256"] = sha256_file(output / "per-query.jsonl")
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset", "evaluation", "tokenizer-json", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.bundle, args.dataset, args.evaluation, args.tokenizer_json, args.output)
    print(
        json.dumps(
            {"questions": result["questions"], "comparisons": result["comparisons"]}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
