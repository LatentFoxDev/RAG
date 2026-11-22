"""Label-free evidence selection over frozen CrossEncoder candidates.

Factorial baselines: independent chunks / paragraph bundles x relevance / lexical
MMR. No new retrieval, generation, learned selector, or access to test labels.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.qasper_diagnose import (
    LocalTokenizer,
    budget_select,
    coverage,
    digest,
    render_context,
)
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import (
    evaluate_ranking,
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
    validate_ranking,
)
from research_agent.retrieval import tokenize

METHODS = ("ce_top8", "lexical_mmr", "paragraph_bundle", "paragraph_bundle_mmr")
BUDGETS = (1024, 2048)
MMR_LAMBDA = 0.7


def selection_units(chunks, scores, grouped):
    units = {}
    low, high = min(scores.values(), default=0), max(scores.values(), default=0)
    for chunk in chunks:
        key = (chunk["document_id"], chunk["paragraph_id"]) if grouped else chunk["id"]
        units.setdefault(key, []).append(chunk)
    result = []
    for members in units.values():
        members = sorted(members, key=lambda c: (c["start"], c["id"]))
        score = max(scores[c["id"]] for c in members)
        relevance = (score - low) / (high - low) if high > low else 1.0
        result.append(
            dict(
                id=min(c["id"] for c in members),
                chunks=members,
                relevance=relevance,
                tokens=set(tokenize(" ".join(c["text"] for c in members))),
            )
        )
    return sorted(result, key=lambda u: u["id"])


def select_evidence(chunks, ranking, method, budget, top_k, counter):
    """The selection boundary has no QA, annotation, reference, or oracle input.

    Raw rendering is shared with the existing baseline: no overlap deduplication
    or uncharged context expansion. Bundles contain only already retrieved chunks.
    """
    if method not in METHODS or type(top_k) is not int or top_k < 1 or type(budget) is not int or budget < 1:
        raise ValueError("选择方法或预算无效")
    corpus = {c["id"]: c for c in chunks}
    scores = {r["chunk_id"]: r["score"] for r in ranking}
    if len(corpus) != len(chunks) or len(scores) != len(ranking) or set(scores) != set(corpus):
        raise ValueError("选择器必须使用完整且无重复的固定候选")
    if any(type(s) not in (int, float) or not math.isfinite(s) for s in scores.values()):
        raise ValueError("候选分数必须有限")
    ordered = sorted(ranking, key=lambda r: (-r["score"], r["chunk_id"]))
    if list(ranking) != ordered:
        raise ValueError("候选分数顺序不一致")
    if method == "ce_top8":
        selected, skipped, used = budget_select(
            [corpus[r["chunk_id"]] for r in ranking[:top_k]], budget, counter
        )
        return dict(
            selected_ids=[c["id"] for c in selected],
            context_budget_units_used=used,
            decisions=[dict(action="baseline_budget_skip", chunk_id=cid) for cid in skipped],
        )
    grouped, diverse = method.startswith("paragraph_bundle"), method.endswith("mmr")
    units = selection_units(chunks, scores, grouped)
    selected, chosen_units, decisions, used = [], [], [], 0
    while units and len(selected) < top_k:
        ranked_units = []
        for unit in units:
            if len(selected) + len(unit["chunks"]) > top_k:
                continue
            redundancy = max(
                (
                    len(unit["tokens"] & other["tokens"]) / max(1, len(unit["tokens"] | other["tokens"]))
                    for other in chosen_units
                ),
                default=0.0,
            )
            value = (
                MMR_LAMBDA * unit["relevance"] - (1 - MMR_LAMBDA) * redundancy
                if diverse
                else unit["relevance"]
            )
            ranked_units.append((value, unit))
        winner = None
        for value, unit in sorted(ranked_units, key=lambda pair: (-pair[0], pair[1]["id"])):
            cost = counter(render_context([*selected, *unit["chunks"]]))
            if cost <= budget:
                winner = unit
                used = cost
                decisions.append(
                    dict(
                        unit_id=unit["id"],
                        marginal_score=value,
                        chunk_ids=[c["id"] for c in unit["chunks"]],
                        cumulative_budget_units=cost,
                    )
                )
                break
        if winner is None:
            break
        selected.extend(winner["chunks"])
        chosen_units.append(winner)
        units = [u for u in units if u["id"] != winner["id"]]
    return dict(selected_ids=[c["id"] for c in selected], context_budget_units_used=used, decisions=decisions)


def load_scores(rerank_dir, bundle, summary, corpus, queries):
    config, report = read_json(rerank_dir / "run_config.json"), read_json(rerank_dir / "summary.json")
    if (
        config["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or report["config_sha256"] != fingerprint(config)
        or config["artifact_sha256"] != summary["artifact_sha256"]
    ):
        raise ValueError("重排报告与固定候选身份不一致")
    records = {r["query_id"]: r for r in report["per_query"]}
    if len(records) != len(report["per_query"]) or set(records) != {r["query_id"] for r in queries}:
        raise ValueError("重排问题集合不完整")
    scores = {}
    for row in queries:
        saved = read_json(rerank_dir / "scores" / f"{digest(row['query_id'].encode())}.json")
        inputs = [
            {k: corpus[r["chunk_id"]][k] for k in ("id", "document_id", "title", "text", "locator")}
            for r in row["candidates"]
        ]
        if (
            saved["query_id"] != row["query_id"]
            or saved["input_sha256"]
            != fingerprint(dict(question=row["question"], inputs=inputs, config=config))
            or records[row["query_id"]]["candidate_sha256"] != row["candidate_sha256"]
        ):
            raise ValueError("逐题重排分数身份不一致")
        ranked = validate_ranking(
            [{**corpus[c["chunk_id"]], "score": c["score"]} for c in saved["ranking"]], inputs
        )
        if ranked != saved["ranking"]:
            raise ValueError("重排分数顺序无效")
        scores[row["query_id"]] = ranked
    return scores, records


def compare_methods(rows, method, metric, subgroup=False):
    compared = []
    for row in rows:
        eligible = row["paragraph_eligible"] if metric == "paragraph" else row["highlight_eligible"]
        if subgroup:
            eligible = eligible and row["multiple_paragraph_references"]
        converted = dict(
            query_id=row["query_id"], paper_id=row["paper_id"], eligible_for_primary_summary=eligible
        )
        for key, name in (("bm25", "ce_top8"), ("cross_encoder", method)):
            value = row["methods"][name]
            converted[key] = dict(
                context=value[metric], context_budget_units_used=value["context_budget_units_used"]
            )
        compared.append(converted)
    if not any(r["eligible_for_primary_summary"] for r in compared):
        return None
    result = paired_summary(compared)
    result["methods"] = {"ce_top8": result["methods"]["bm25"], method: result["methods"]["cross_encoder"]}
    return result


def run_selection(bundle, dataset_dir, rerank_dir, output, tokenizer):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "dev":
        raise ValueError("该固定对照只用于 dev，不选取或训练最终模型")
    if summary["policy"]["tokenizer"] != tokenizer.identity or summary["policy"]["top_k"] != 8:
        raise ValueError("tokenizer 或 Top-K 与预定协议不一致")
    scores, original = load_scores(rerank_dir, bundle, summary, corpus, queries)
    source = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for paper in source.values() for q in paper["qas"]}
    protocol = dict(
        created_at=datetime.now(UTC).isoformat(),
        budgets=list(BUDGETS),
        top_k=8,
        methods=list(METHODS),
        mmr_lambda=MMR_LAMBDA,
        relevance="per_query_minmax_cross_encoder_logits",
        redundancy="jaccard_of_existing_unicode_lexical_tokens_without_title",
        bundle_score="maximum_member_cross_encoder_relevance",
        bundle_scope="all_same_paragraph_members_in_frozen_candidates_only",
        policy=summary["policy"],
        dataset_sha256=summary["dataset_sha256"],
        rerank_summary_sha256=digest((rerank_dir / "summary.json").read_bytes()),
        implementation_sha256={
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in ("qasper_select.py", "qasper_diagnose.py", "qasper_rerank.py", "qasper_highlights.py")
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "protocol.json", protocol)
    started, by_budget = time.perf_counter(), {budget: [] for budget in BUDGETS}
    with (output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for index, query in enumerate(queries):
            qid, pid = query["query_id"], query["paper_id"]
            ranking = scores[qid]
            # Only provenance and scores cross the selector boundary.
            chunks = [
                {
                    k: corpus[r["chunk_id"]][k]
                    for k in ("id", "document_id", "title", "text", "locator", "paragraph_id", "start", "end")
                }
                for r in ranking
            ]
            selected = {
                budget: {
                    method: select_evidence(chunks, ranking, method, budget, 8, tokenizer.count)
                    for method in METHODS
                }
                for budget in BUDGETS
            }
            # Evidence is accessed only after all selections are frozen.
            refs = query["reference_sets"]
            hrefs, haudit = highlight_references(qas[qid], refs, paragraphs[pid])
            for budget, variants in selected.items():
                row = dict(
                    query_id=qid,
                    paper_id=pid,
                    budget=budget,
                    paragraph_eligible=query["eligible_for_primary_summary"],
                    highlight_eligible=query["eligible_for_primary_summary"] and bool(hrefs),
                    multiple_paragraph_references=bool(refs)
                    and min(len(r["paragraph_alternatives"]) for r in refs) > 1,
                    highlight_audit=haudit,
                    candidate_sha256=query["candidate_sha256"],
                    methods={},
                )
                for method, selection in variants.items():
                    records = [corpus[cid] for cid in selection["selected_ids"]]
                    row["methods"][method] = dict(
                        **selection,
                        paragraph=coverage(refs, records, paragraphs[pid]),
                        highlight=highlight_coverage(hrefs, records, paragraphs[pid]),
                    )
                if budget == summary["policy"]["context_budget"]:
                    baseline = evaluate_ranking(
                        query, ranking, corpus, paragraphs[pid], summary["policy"], tokenizer.count
                    )
                    if (
                        baseline != original[qid]["cross_encoder"]
                        or row["methods"]["ce_top8"]["selected_ids"] != baseline["selected_ids"]
                    ):
                        raise ValueError("无法复现原始重排基线")
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                by_budget[budget].append(row)
            if (index + 1) % 100 == 0:
                print(f"集合选择评测 {index + 1}/{len(queries)}", flush=True)
    results = {}
    for budget, rows in by_budget.items():
        results[str(budget)] = {}
        for method in METHODS[1:]:
            results[str(budget)][method] = {
                "paragraph": compare_methods(rows, method, "paragraph"),
                "highlight": compare_methods(rows, method, "highlight"),
                "multiple_paragraphs": compare_methods(rows, method, "paragraph", True),
            }
    report = dict(
        questions=len(queries),
        protocol_sha256=fingerprint(protocol),
        comparisons=results,
        seconds=time.perf_counter() - started,
        per_query_sha256=digest((output / "per-query.jsonl").read_bytes()),
        limitations=[
            "开发集固定参数探索，不是最优方法或独立测试；多个比较区间未做多重比较校正。",
            "MMR 使用词面 Jaccard，不代表语义 MMR；覆盖的是结构上下文，不保证事实互补。",
            "同段成组可能偏好整段指标，需同时查看高亮指标和实际预算使用。",
            "预算上限相同不等于实际 token 用量相同，所有方法报告实际开销。",
            "没有新检索、模型推理或训练；未使用黄金标签选择证据。",
        ],
    )
    publish_new(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description="固定候选的无训练证据集合选择对照")
    for name in ("bundle", "dataset-dir", "rerank-dir", "output", "tokenizer-json"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = run_selection(
        args.bundle, args.dataset_dir, args.rerank_dir, args.output, LocalTokenizer(args.tokenizer_json, 128)
    )
    print(
        json.dumps(
            {
                b: {
                    m: {
                        metric: v[metric]["methods"][m]["complete_context_count"]
                        for metric in ("paragraph", "highlight")
                    }
                    for m, v in results.items()
                }
                for b, results in report["comparisons"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
