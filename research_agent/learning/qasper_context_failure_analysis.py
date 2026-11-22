"""Post-hoc, annotation-grounded failure analysis of frozen retrieval rankings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_highlights import (
    highlight_coverage,
    highlight_references,
    span_is_covered,
)
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def first_complete_rank(references, ranking, corpus, paragraphs):
    """First saved prefix that covers one complete highlighted reference; None means >50 or absent."""
    if not references:
        return None
    for k in range(1, len(ranking) + 1):
        chunks = [corpus[cid] for cid in ranking[:k]]
        if highlight_coverage(references, chunks, paragraphs)["complete_any"]:
            return k
    return None


def top_evidence_annotation(cid, references, corpus, paragraphs):
    chunk = corpus[cid]
    matches = []
    for ref in references:
        for target in ref["targets"]:
            if any(
                span_is_covered(loc, [chunk], paragraphs[loc["paragraph_id"]]) for loc in target["locations"]
            ):
                matches.append(target["text"])
    return dict(
        id=cid,
        paragraph_id=chunk["paragraph_id"],
        text=chunk["text"],
        complete_highlights=list(dict.fromkeys(matches)),
    )


def analyze(bundle, dataset_dir, experiment, audit_dir, output):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    verified = read_json(audit_dir / "verification.json")
    if (
        summary["split"] != "dev"
        or report["protocol_sha256"] != fingerprint(protocol)
        or verified["status"] != "passed"
        or verified["input_summary_sha256"] != digest((experiment / "summary.json").read_bytes())
    ):
        raise ValueError("数据或原始实验没有通过身份核验")
    data = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {qa["question_id"]: qa for paper in data.values() for qa in paper["qas"]}
    papers, rows = {}, []
    for q in queries:
        qid, pid = q["query_id"], q["paper_id"]
        if pid not in papers:
            path = experiment / "papers" / f"{digest(pid.encode())}.json"
            if verified["paper_file_sha256"].get(path.name) != digest(path.read_bytes()):
                raise ValueError("已核验的逐篇记录发生变化")
            saved = read_json(path)
            if saved["paper_id"] != pid or saved["protocol_sha256"] != fingerprint(protocol):
                raise ValueError("逐篇记录身份不一致")
            papers[pid] = {r["query_id"]: r for r in saved["queries"]}
        row = papers[pid][qid]
        hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
        if not (q["eligible_for_primary_summary"] and hrefs):
            continue
        rankings = row["rankings"]
        before, after = (rankings[name] for name in ("independent", "late_chunking"))
        a8, b8 = (
            highlight_coverage(hrefs, [corpus[c] for c in ids[:8]], paragraphs[pid])["complete_any"]
            for ids in (before, after)
        )
        category = (
            "improved"
            if b8 and not a8
            else "regressed"
            if a8 and not b8
            else "both_complete"
            if a8
            else "both_incomplete"
        )
        if (
            a8 != row["highlights"]["independent"]["8"]["complete_any"]
            or b8 != row["highlights"]["late_chunking"]["8"]["complete_any"]
        ):
            raise ValueError("逐题高亮覆盖重算不一致")
        first_a = first_complete_rank(hrefs, before, corpus, paragraphs[pid])
        first_b = first_complete_rank(hrefs, after, corpus, paragraphs[pid])
        rows.append(
            dict(
                query_id=qid,
                paper_id=pid,
                question=q["question"],
                category=category,
                independent_first_complete_rank=first_a,
                late_first_complete_rank=first_b,
                independent_unique_paragraphs_8=len({corpus[c]["paragraph_id"] for c in before[:8]}),
                late_unique_paragraphs_8=len({corpus[c]["paragraph_id"] for c in after[:8]}),
                shared_chunk_count_8=len(set(before[:8]) & set(after[:8])),
                annotated_highlights=[
                    dict(annotation_index=r["annotation_index"], targets=[t["text"] for t in r["targets"]])
                    for r in hrefs
                ],
                independent_top8=[
                    top_evidence_annotation(c, hrefs, corpus, paragraphs[pid]) for c in before[:8]
                ],
                late_top8=[top_evidence_annotation(c, hrefs, corpus, paragraphs[pid]) for c in after[:8]],
                review_status="automatic_mapping_not_human_review",
            )
        )
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    if len(rows) != report["highlight_eligible"]:
        raise ValueError("高亮统计样本数不一致")
    agg = {}
    for category, group in groups.items():
        agg[category] = dict(
            questions=len(group),
            papers=len({r["paper_id"] for r in group}),
            late_complete_by_50=sum(r["late_first_complete_rank"] is not None for r in group),
            late_missing_from_saved_50=sum(r["late_first_complete_rank"] is None for r in group),
            mean_independent_unique_paragraphs_8=mean(r["independent_unique_paragraphs_8"] for r in group),
            mean_late_unique_paragraphs_8=mean(r["late_unique_paragraphs_8"] for r in group),
            mean_shared_chunks_8=mean(r["shared_chunk_count_8"] for r in group),
            late_complete_rank_bins=dict(
                Counter(
                    "1-8"
                    if r["late_first_complete_rank"] is not None and r["late_first_complete_rank"] <= 8
                    else "9-50"
                    if r["late_first_complete_rank"] is not None
                    else "not_complete_in_50"
                    for r in group
                )
            ),
        )
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "cases.json", rows)
    result = dict(
        questions=len(rows),
        groups=agg,
        source_summary_sha256=digest((experiment / "summary.json").read_bytes()),
        cases_sha256=digest((output / "cases.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "事后开发集描述；未标注片段不能当负例，未作因果归因。",
            "单片段高亮标签仅匹配完整高亮，多个片段联合覆盖另行计算。",
            "前 50 未完整覆盖不表示证据不在全文，也不表示其他片段不能回答。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="上下文编码的逐题高亮失败分析")
    for name in ("bundle", "dataset-dir", "experiment", "audit-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(analyze(args.bundle, args.dataset_dir, args.experiment, args.audit_dir, args.output)["groups"])


if __name__ == "__main__":
    main()
