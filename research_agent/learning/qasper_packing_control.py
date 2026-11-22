"""Post-hoc packing control: relevance-only backfill over the same frozen pool."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.qasper_diagnose import LocalTokenizer, coverage, digest, render_context
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json, read_rows
from research_agent.learning.qasper_select import METHODS, compare_methods, load_scores


def select_budget_fill(chunks, ranking, budget, top_k, counter):
    """Rank-order skip-and-continue, stopping at top_k *selected* chunks."""
    if type(budget) is not int or budget < 0 or type(top_k) is not int or top_k < 1:
        raise ValueError("补选预算或片段数量无效")
    corpus = {c["id"]: c for c in chunks}
    ids = [r["chunk_id"] for r in ranking]
    if len(corpus) != len(chunks) or len(set(ids)) != len(ids) or set(ids) != set(corpus):
        raise ValueError("补选必须使用无重复的完整固定候选")
    if any(type(r["score"]) not in (int, float) or not math.isfinite(r["score"]) for r in ranking):
        raise ValueError("候选分数无效")
    if ranking != sorted(ranking, key=lambda r: (-r["score"], r["chunk_id"])):
        raise ValueError("候选分数顺序不一致")
    selected, used = [], 0
    for row in ranking:
        if len(selected) == top_k or budget == 0:
            break
        proposed = [*selected, corpus[row["chunk_id"]]]
        cost = counter(render_context(proposed))
        if cost <= budget:
            selected, used = proposed, cost
    return dict(selected_ids=[c["id"] for c in selected], context_budget_units_used=used, decisions=[])


def compare_to_backfill(rows, method, metric, subgroup=False):
    converted = [{**r, "methods": {**r["methods"], "ce_top8": r["methods"]["ce_budget_fill"]}} for r in rows]
    # Preserve the old baseline under a distinct name when evaluating its difference.
    name = "original_ce_top8" if method == "ce_top8" else method
    if method == "ce_top8":
        for original, row in zip(rows, converted, strict=True):
            row["methods"][name] = original["methods"][method]
    result = compare_methods(converted, name, metric, subgroup)
    if result is not None:
        result["methods"]["ce_budget_fill"] = result["methods"].pop("ce_top8")
    return result


def run_control(bundle, dataset_dir, rerank_dir, selection_dir, cost_dir, output, tokenizer):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "dev" or summary["policy"]["tokenizer"] != tokenizer.identity:
        raise ValueError("划分或 tokenizer 不匹配")
    scores, _ = load_scores(rerank_dir, bundle, summary, corpus, queries)
    original = read_json(selection_dir / "summary.json")
    protocol = read_json(selection_dir / "protocol.json")
    controlled = read_json(cost_dir / "summary.json")
    cp = read_json(cost_dir / "protocol.json")
    if (
        original["per_query_sha256"] != digest((selection_dir / "per-query.jsonl").read_bytes())
        or original["protocol_sha256"] != fingerprint(protocol)
        or controlled["protocol_sha256"] != fingerprint(cp)
        or cp["selection_summary_sha256"] != digest((selection_dir / "summary.json").read_bytes())
        or protocol["rerank_summary_sha256"] != digest((rerank_dir / "summary.json").read_bytes())
    ):
        raise ValueError("原集合对照产物身份不一致")
    main_rows = read_rows(selection_dir / "per-query.jsonl")
    conditions = {
        "cap_1024": [r for r in main_rows if r["budget"] == 1024],
        "cap_2048": [r for r in main_rows if r["budget"] == 2048],
        "baseline_actual_cost": controlled["per_query"],
    }
    for rows in conditions.values():
        if len(rows) != len(queries) or {r["query_id"] for r in rows} != {q["query_id"] for q in queries}:
            raise ValueError("对照问题集合不完整")
    data = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for p in data.values() for q in p["qas"]}
    indexed = {q["query_id"]: q for q in queries}
    output.mkdir(parents=True, exist_ok=False)
    publish_new(
        output / "protocol.json",
        dict(
            created_at=datetime.now(UTC).isoformat(),
            purpose="post_hoc_control_of_candidate_backfill_not_parameter_search",
            baseline="ce_budget_fill",
            top_k=8,
            conditions=list(conditions),
            prior_summary_sha256=digest((selection_dir / "summary.json").read_bytes()),
            prior_cost_control_sha256=digest((cost_dir / "summary.json").read_bytes()),
            implementation_sha256=digest(Path(__file__).read_bytes()),
            tokenizer=tokenizer.identity,
        ),
    )
    comparisons = {}
    with (output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for condition, rows in conditions.items():
            for row in rows:
                qid, pid = row["query_id"], row["paper_id"]
                budget = row["budget"] if "budget" in row else row["effective_budget"]
                chunks = [{k: corpus[c["chunk_id"]][k] for k in ("id", "title", "text")} for c in scores[qid]]
                selected = select_budget_fill(chunks, scores[qid], budget, 8, tokenizer.count)
                # Labels enter only after the new selection has been fixed.
                refs = indexed[qid]["reference_sets"]
                hrefs, _ = highlight_references(qas[qid], refs, paragraphs[pid])
                records = [corpus[cid] for cid in selected["selected_ids"]]
                row["methods"]["ce_budget_fill"] = dict(
                    **selected,
                    paragraph=coverage(refs, records, paragraphs[pid]),
                    highlight=highlight_coverage(hrefs, records, paragraphs[pid]),
                )
                stream.write(json.dumps(dict(condition=condition, **row), ensure_ascii=False) + "\n")
            comparisons[condition] = {
                method: {
                    "paragraph": compare_to_backfill(rows, method, "paragraph"),
                    "highlight": compare_to_backfill(rows, method, "highlight"),
                    "multiple_paragraphs": compare_to_backfill(rows, method, "paragraph", True),
                }
                for method in METHODS
            }
            print(f"补选机制控制完成：{condition}", flush=True)
    result = dict(
        questions=len(queries),
        comparisons=comparisons,
        per_query_sha256=digest((output / "per-query.jsonl").read_bytes()),
        limitations=[
            "发现预算补选机制差异后追加的开发集对照，不是预注册独立验证。",
            "不修改原方法、lambda、候选、模型或证据标注；没有新的模型推理。",
            "统一允许补选仍不意味着实际用量相同；保留逐题原基线实际用量上限。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="控制预算补选机制的固定候选对照")
    for name in (
        "bundle",
        "dataset-dir",
        "rerank-dir",
        "selection-dir",
        "cost-dir",
        "output",
        "tokenizer-json",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run_control(
        args.bundle,
        args.dataset_dir,
        args.rerank_dir,
        args.selection_dir,
        args.cost_dir,
        args.output,
        LocalTokenizer(args.tokenizer_json, 128),
    )
    print(json.dumps({"questions": result["questions"], "conditions": list(result["comparisons"])}))


if __name__ == "__main__":
    main()
