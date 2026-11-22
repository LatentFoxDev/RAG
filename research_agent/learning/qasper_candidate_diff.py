"""Describe unique candidates between two frozen, jointly reranked QASPER pools.

Annotation overlap is not a relevance judgment. Model scores and snippets are
preserved for review; the script never marks unannotated text as a negative.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_answer_live import answer_references
from research_agent.learning.qasper_diagnose import coverage, digest, paper_chunks, reference_sets
from research_agent.learning.qasper_highlights import (
    highlight_coverage,
    highlight_references,
    span_is_covered,
)
from research_agent.learning.qasper_rerank import fingerprint, publish_new, read_json

ARMS = ("independent", "fusion")


def evidence_overlap(chunk, references, paragraphs):
    """Describe a chunk's overlap with mapped highlight targets; never assign relevance."""
    complete, partial, paragraph_match = set(), set(), False
    for reference in references:
        for number, target in enumerate(reference["targets"]):
            label = f"{reference['annotation_index']}:{number}"
            for loc in target["locations"]:
                if loc["paragraph_id"] != chunk["paragraph_id"]:
                    continue
                paragraph_match = True
                text = paragraphs[loc["paragraph_id"]]
                if span_is_covered(loc, [chunk], text):
                    complete.add(label)
                else:
                    start, end = max(loc["start"], chunk["start"]), min(loc["end"], chunk["end"])
                    if start < end and text[start:end].strip():
                        partial.add(label)
    partial -= complete
    if complete:
        category = "covers_full_marked_highlight"
    elif partial:
        category = "overlaps_marked_highlight_partially"
    elif paragraph_match:
        category = "marked_paragraph_without_highlight_overlap"
    else:
        category = "no_mapped_highlight_overlap_unjudged"
    return dict(category=category, full_target_ids=sorted(complete), partial_target_ids=sorted(partial))


def covered_distinct_targets(references, chunks, paragraphs):
    """Deduplicate identical highlighted texts; alternatives remain separate in primary metrics."""
    targets = {}
    for ref in references:
        for target in ref["targets"]:
            targets.setdefault(target["text"], []).extend(target["locations"])
    return {
        text
        for text, locations in targets.items()
        if any(span_is_covered(loc, chunks, paragraphs[loc["paragraph_id"]]) for loc in locations)
    }


def analyze(dataset_dir, sample_dir, retrieval, retrieval_audit, invariance_audit, output):
    sample = read_json(sample_dir / "sample.json")
    protocol, report = read_json(retrieval / "protocol.json"), read_json(retrieval / "summary.json")
    audit, invariance = (
        read_json(retrieval_audit / "verification.json"),
        read_json(invariance_audit / "verification.json"),
    )
    raw = (dataset_dir / "qasper-test-v0.3.json").read_bytes()
    if (
        sample["split"] != "test"
        or digest(raw) != sample["dataset_sha256"]
        or protocol["sample_sha256"] != digest((sample_dir / "sample.json").read_bytes())
        or report["protocol_sha256"] != fingerprint(protocol)
        or report["prepared_sha256"] != digest((retrieval / "prepared.json").read_bytes())
        or audit["status"] != "passed"
        or audit["retrieval_sha256"] != digest((retrieval / "summary.json").read_bytes())
        or invariance["status"] != "passed"
        or invariance["questions"] != sample["count"]
    ):
        raise ValueError("样本、已核验检索结果或评审身份不一致")
    data = json.loads(raw)
    records = read_json(retrieval / "prepared.json")
    if len(records) != sample["count"] or [(r["paper_id"], r["query_id"]) for r in records] != [
        (r["paper_id"], r["query_id"]) for r in sample["papers"]
    ]:
        raise ValueError("样本题目集合不完整")
    rows = []
    for record in records:
        pid, qid = record["paper_id"], record["query_id"]
        paper = data[pid]
        matches = [q for q in paper["qas"] if q["question_id"] == qid]
        if len(matches) != 1 or matches[0]["question"] != record["question"]:
            raise ValueError("论文或问题原文不一致")
        qa = matches[0]
        chunks, paragraphs = paper_chunks(pid, paper, 900, 120)
        by_id = {c["id"]: c for c in chunks}
        refs, _, disagree = reference_sets(qa, paragraphs)
        hrefs, _ = highlight_references(qa, refs, paragraphs)
        if disagree or not refs or not hrefs:
            raise ValueError("问题不符合冻结样本的标注条件")
        pools = {arm: record["arms"][arm]["candidate_ids"] for arm in ARMS}
        sets = {arm: set(ids) for arm, ids in pools.items()}
        shared = sets["independent"] & sets["fusion"]
        unique = {
            "independent": sets["independent"] - sets["fusion"],
            "fusion": sets["fusion"] - sets["independent"],
        }
        union = set.union(*sets.values())
        scores = record["scores"]
        if (
            set(scores) != union
            or any(cid not in by_id for cid in union)
            or any(not math.isfinite(score) for score in scores.values())
        ):
            raise ValueError("评分或来源与候选不一致")
        ranks = {arm: sorted(pools[arm], key=lambda cid: (-scores[cid], cid)) for arm in ARMS}
        for arm in ARMS:
            if len(pools[arm]) != len(sets[arm]) or ranks[arm][:8] != record["arms"][arm]["rerank_top8"]:
                raise ValueError("候选重复或重排结果无法复现")
        highlight = {
            name: highlight_coverage(hrefs, [by_id[c] for c in ids], paragraphs)
            for name, ids in (("shared", sorted(shared)), *[(arm, pools[arm]) for arm in ARMS])
        }
        paragraph = {
            name: coverage(refs, [by_id[c] for c in ids], paragraphs)
            for name, ids in (("shared", sorted(shared)), *[(arm, pools[arm]) for arm in ARMS])
        }
        covered_targets = {
            name: covered_distinct_targets(hrefs, [by_id[c] for c in ids], paragraphs)
            for name, ids in (("shared", sorted(shared)), *[(arm, pools[arm]) for arm in ARMS])
        }
        exclusive = {}
        for arm in ARMS:
            rank_map = {cid: rank for rank, cid in enumerate(ranks[arm], 1)}
            pool_rank = {cid: rank for rank, cid in enumerate(pools[arm], 1)}
            exclusive[arm] = []
            for cid in sorted(unique[arm], key=lambda cid: (rank_map[cid], cid)):
                chunk = by_id[cid]
                exclusive[arm].append(
                    dict(
                        chunk_id=cid,
                        paragraph_id=chunk["paragraph_id"],
                        section=chunk["section"],
                        locator=chunk["locator"],
                        text=chunk["text"],
                        retrieval_rank=pool_rank[cid],
                        rerank_rank=rank_map[cid],
                        rerank_score=scores[cid],
                        annotation_overlap=evidence_overlap(chunk, hrefs, paragraphs),
                        review_status="unreviewed_annotation_overlap_is_not_support_judgment",
                    )
                )
        rows.append(
            dict(
                query_id=qid,
                paper_id=pid,
                question=qa["question"],
                reference_answers=answer_references(qa),
                annotated_highlights=hrefs,
                pool_counts={arm: len(pools[arm]) for arm in ARMS},
                shared_count=len(shared),
                only_counts={arm: len(unique[arm]) for arm in ARMS},
                same_rerank_top8=ranks["independent"][:8] == ranks["fusion"][:8],
                same_selected=record["arms"]["independent"]["selected"]
                == record["arms"]["fusion"]["selected"],
                budget_skipped={arm: record["arms"][arm]["skipped_ids"] for arm in ARMS},
                full_highlight=highlight,
                distinct_highlight_targets_covered={
                    name: sorted(targets) for name, targets in covered_targets.items()
                },
                extra_targets_over_shared={
                    arm: sorted(covered_targets[arm] - covered_targets["shared"]) for arm in ARMS
                },
                full_paragraph=paragraph,
                exclusive_candidates=exclusive,
            )
        )
    differing = [r for r in rows if any(r["only_counts"].values())]
    category_counts = {
        arm: Counter(
            c["annotation_overlap"]["category"] for r in differing for c in r["exclusive_candidates"][arm]
        )
        for arm in ARMS
    }
    rank_bins = {
        arm: Counter(
            "1-8"
            if c["rerank_rank"] <= 8
            else "9-16"
            if c["rerank_rank"] <= 16
            else "17-32"
            if c["rerank_rank"] <= 32
            else "33-50"
            for r in differing
            for c in r["exclusive_candidates"][arm]
        )
        for arm in ARMS
    }
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "per-question.json", rows)
    result = dict(
        questions=len(rows),
        differing_candidate_questions=len(differing),
        same_rerank_top8=sum(r["same_rerank_top8"] for r in rows),
        same_selected=sum(r["same_selected"] for r in rows),
        questions_with_budget_skips=sum(any(r["budget_skipped"][a] for a in ARMS) for r in rows),
        exclusive_candidates={arm: sum(r["only_counts"][arm] for r in differing) for arm in ARMS},
        exclusive_annotation_categories={arm: dict(category_counts[arm]) for arm in ARMS},
        exclusive_rerank_rank_bins={arm: dict(rank_bins[arm]) for arm in ARMS},
        full_highlight_50={
            name: sum(r["full_highlight"][name]["complete_any"] for r in rows) for name in ("shared", *ARMS)
        },
        full_paragraph_50={
            name: sum(r["full_paragraph"][name]["complete_any"] for r in rows) for name in ("shared", *ARMS)
        },
        counts_improved_over_shared={
            arm: sum(
                r["full_highlight"][arm]["best_reference_fraction"]
                > r["full_highlight"]["shared"]["best_reference_fraction"]
                for r in rows
            )
            for arm in ARMS
        },
        questions_with_extra_distinct_highlight_targets={
            arm: sum(bool(r["extra_targets_over_shared"][arm]) for r in rows) for arm in ARMS
        },
        total_extra_distinct_highlight_targets={
            arm: sum(len(r["extra_targets_over_shared"][arm]) for r in rows) for arm in ARMS
        },
        sample_sha256=digest((sample_dir / "sample.json").read_bytes()),
        retrieval_summary_sha256=digest((retrieval / "summary.json").read_bytes()),
        per_question_sha256=digest((output / "per-question.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "事后描述已用过的 30 题；结果不能用于继续对同批测试样本选参。",
            "未标注片段仍可能回答问题；标注字符重叠不是相关性或支持关系的判定。",
            "完整高亮指标基于至少一套可映射替代标注，不等价于必要证据或答案质量。",
            "额外高亮按文本去重，仅作不同标注线索的描述，不要求合并所有替代标注。",
            "候选间排名是同一预训练 CrossEncoder 的打分，不证明其相关性判断正确。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="检查冻结候选的差异与证据位置")
    for name in ("dataset-dir", "sample-dir", "retrieval", "retrieval-audit", "invariance-audit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        args.dataset_dir,
        args.sample_dir,
        args.retrieval,
        args.retrieval_audit,
        args.invariance_audit,
        args.output,
    )
    print({k: v for k, v in result.items() if k not in {"limitations", "per_question_sha256"}})


if __name__ == "__main__":
    main()
