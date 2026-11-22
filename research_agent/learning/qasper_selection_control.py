"""Per-query baseline-used-budget control for all predeclared selectors.

Actual cost must not exceed the frozen CE baseline's cost. This is a secondary
control, not parameter search, and does not call any model or inspect test data.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from research_agent.learning.qasper_diagnose import LocalTokenizer, coverage, digest, render_context
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json, read_rows
from research_agent.learning.qasper_select import METHODS, compare_methods, load_scores, select_evidence


def controlled_selection(chunks, ranking, baseline_ids, baseline_cost, counter):
    corpus = {c["id"]: c for c in chunks}
    if type(baseline_cost) is not int or baseline_cost < 0:
        raise ValueError("基线实际用量无效")
    if len(set(baseline_ids)) != len(baseline_ids) or not set(baseline_ids) <= set(corpus):
        raise ValueError("基线选中片段不属于候选")
    if counter(render_context([corpus[cid] for cid in baseline_ids])) != baseline_cost:
        raise ValueError("基线实际用量与文本不一致")
    if baseline_cost == 0:
        return {
            method: dict(selected_ids=[], context_budget_units_used=0, decisions=[]) for method in METHODS
        }
    selected = {
        method: select_evidence(chunks, ranking, method, baseline_cost, 8, counter) for method in METHODS
    }
    if selected["ce_top8"]["selected_ids"] != baseline_ids:
        raise ValueError("收紧到实际用量后无法复现基线，不可进行配对对照")
    if any(result["context_budget_units_used"] > baseline_cost for result in selected.values()):
        raise ValueError("选择器超出逐题基线实际预算")
    return selected


def run_control(bundle, dataset_dir, rerank_dir, selection_dir, output, tokenizer):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "dev" or summary["policy"]["tokenizer"] != tokenizer.identity:
        raise ValueError("划分或 tokenizer 不匹配")
    scores, _ = load_scores(rerank_dir, bundle, summary, corpus, queries)
    selection_summary = read_json(selection_dir / "summary.json")
    protocol = read_json(selection_dir / "protocol.json")
    if (
        selection_summary["protocol_sha256"] != fingerprint(protocol)
        or selection_summary["per_query_sha256"] != digest((selection_dir / "per-query.jsonl").read_bytes())
        or protocol["rerank_summary_sha256"] != digest((rerank_dir / "summary.json").read_bytes())
    ):
        raise ValueError("集合实验身份或产物指纹不一致")
    original = [r for r in read_rows(selection_dir / "per-query.jsonl") if r["budget"] == 2048]
    indexed = {r["query_id"]: r for r in original}
    if len(indexed) != len(original) or set(indexed) != {q["query_id"] for q in queries}:
        raise ValueError("主预算问题集合不完整")
    data = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {qa["question_id"]: qa for paper in data.values() for qa in paper["qas"]}
    output.mkdir(parents=True, exist_ok=False)
    control_protocol = dict(
        nominal_budget=2048,
        effective_budget="each_query_ce_top8_actual_tokens",
        methods=list(METHODS),
        selection_summary_sha256=digest((selection_dir / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        selector_implementation_sha256=digest((Path(__file__).parent / "qasper_select.py").read_bytes()),
    )
    publish_new(output / "protocol.json", control_protocol)
    rows = []
    started = time.perf_counter()
    for index, query in enumerate(queries):
        qid, pid = query["query_id"], query["paper_id"]
        baseline = indexed[qid]["methods"]["ce_top8"]
        ranking = scores[qid]
        chunks = [
            {
                k: corpus[r["chunk_id"]][k]
                for k in ("id", "document_id", "title", "text", "locator", "paragraph_id", "start", "end")
            }
            for r in ranking
        ]
        selected = controlled_selection(
            chunks, ranking, baseline["selected_ids"], baseline["context_budget_units_used"], tokenizer.count
        )
        refs = query["reference_sets"]
        hrefs, _ = highlight_references(qas[qid], refs, paragraphs[pid])
        row = dict(
            query_id=qid,
            paper_id=pid,
            paragraph_eligible=query["eligible_for_primary_summary"],
            highlight_eligible=query["eligible_for_primary_summary"] and bool(hrefs),
            multiple_paragraph_references=bool(refs)
            and min(len(r["paragraph_alternatives"]) for r in refs) > 1,
            effective_budget=baseline["context_budget_units_used"],
            methods={},
        )
        for method, selection in selected.items():
            records = [corpus[cid] for cid in selection["selected_ids"]]
            row["methods"][method] = dict(
                **selection,
                paragraph=coverage(refs, records, paragraphs[pid]),
                highlight=highlight_coverage(hrefs, records, paragraphs[pid]),
            )
        if (
            row["methods"]["ce_top8"]["paragraph"] != baseline["paragraph"]
            or row["methods"]["ce_top8"]["highlight"] != baseline["highlight"]
        ):
            raise ValueError("基线证据指标与冻结记录不一致")
        rows.append(row)
        if (index + 1) % 100 == 0:
            print(f"逐题用量控制 {index + 1}/{len(queries)}", flush=True)
    comparisons = {
        method: {
            "paragraph": compare_methods(rows, method, "paragraph"),
            "highlight": compare_methods(rows, method, "highlight"),
            "multiple_paragraphs": compare_methods(rows, method, "paragraph", True),
        }
        for method in METHODS[1:]
    }
    report = dict(
        questions=len(rows),
        protocol_sha256=fingerprint(control_protocol),
        comparisons=comparisons,
        per_query=rows,
        seconds=time.perf_counter() - started,
        limitations=[
            "次要用量控制，不是独立测试。每题方法用量不超过基线，但不强制填满预算。",
            "固定候选和所有预定选择器；不根据验证分数选择参数，也不调用生成模型。",
        ],
    )
    publish_new(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="逐题不超过基线实际用量的证据选择控制")
    for name in ("bundle", "dataset-dir", "rerank-dir", "selection-dir", "output", "tokenizer-json"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run_control(
        args.bundle,
        args.dataset_dir,
        args.rerank_dir,
        args.selection_dir,
        args.output,
        LocalTokenizer(args.tokenizer_json, 128),
    )
    print(
        json.dumps(
            {
                method: {
                    metric: value[metric]["methods"][method]["complete_context_count"]
                    for metric in ("paragraph", "highlight")
                }
                for method, value in result["comparisons"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
