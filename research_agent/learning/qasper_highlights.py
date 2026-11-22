"""Secondary, annotation-grounded sentence-span audit of frozen rerank results.

This does not tune/select a model or generate new evidence. It reuses published
rankings and maps original highlighted evidence with whitespace-only normalization.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest, normalized
from research_agent.learning.qasper_rerank import (
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
)


def occurrences(text, needle):
    parts, offsets = [], []
    for match in re.finditer(r"\S+", text):
        if parts:
            parts.append(" ")
            offsets.append(match.start() - 1)
        parts.append(match.group())
        offsets.extend(range(match.start(), match.end()))
    flat, target = "".join(parts), normalized(needle)
    if not target:
        return []
    found, start = [], 0
    while (index := flat.find(target, start)) >= 0:
        found.append((offsets[index], offsets[index + len(target) - 1] + 1))
        start = index + 1
    return found


def highlight_references(qa, paragraph_references, paragraphs):
    references, audit = [], []
    for reference in paragraph_references:
        index = reference["annotation_index"]
        highlights = qa["answers"][index]["answer"].get("highlighted_evidence", [])
        if not isinstance(highlights, list) or any(not isinstance(s, str) for s in highlights):
            raise ValueError("高亮证据格式无效")
        highlights = list(dict.fromkeys(normalized(s) for s in highlights))
        pids = sorted({pid for group in reference["paragraph_alternatives"] for pid in group})
        targets = []
        for text in highlights:
            matches = [
                dict(paragraph_id=pid, start=start, end=end)
                for pid in pids
                for start, end in occurrences(paragraphs[pid], text)
            ]
            targets.append(dict(text=text, locations=matches))
        if not highlights or any(not s for s in highlights):
            reason = "no_nonempty_highlights"
        elif any(not target["locations"] for target in targets):
            reason = "highlight_mapping_failed"
        else:
            reason = "eligible_highlight_reference"
            references.append(dict(annotation_index=index, targets=targets))
        audit.append(
            dict(
                annotation_index=index,
                reason=reason,
                targets=len(targets),
                mapped_targets=sum(bool(t["locations"]) for t in targets),
            )
        )
    return references, audit


def span_is_covered(location, chunks, text):
    start, end = location["start"], location["end"]
    cursor = start
    intervals = sorted(
        (c["start"], c["end"]) for c in chunks if c["paragraph_id"] == location["paragraph_id"]
    )
    for left, right in intervals:
        left, right = max(start, left), min(end, right)
        if right <= cursor:
            continue
        if text[cursor:left].strip():
            return False
        cursor = max(cursor, right)
        if cursor >= end:
            return True
    return not text[cursor:end].strip()


def highlight_coverage(references, chunks, paragraphs):
    rows = []
    for reference in references:
        hits = sum(
            any(span_is_covered(loc, chunks, paragraphs[loc["paragraph_id"]]) for loc in target["locations"])
            for target in reference["targets"]
        )
        total = len(reference["targets"])
        rows.append(
            dict(
                annotation_index=reference["annotation_index"],
                covered=hits,
                total=total,
                fraction=hits / total,
                complete=hits == total,
            )
        )
    return dict(
        complete_any=any(r["complete"] for r in rows),
        best_reference_fraction=max((r["fraction"] for r in rows), default=None),
        references=rows,
    )


def audit_highlights(bundle, dataset_dir, rerank_dir, output):
    original, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    config, report = read_json(rerank_dir / "run_config.json"), read_json(rerank_dir / "summary.json")
    if config["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes()) or report[
        "config_sha256"
    ] != fingerprint(config):
        raise ValueError("重排实验与冻结基线身份不一致")
    source = read_json(dataset_dir / f"qasper-{original['split']}-v0.3.json")
    qa_by_id = {qa["question_id"]: qa for paper in source.values() for qa in paper["qas"]}
    indexed = {r["query_id"]: r for r in report["per_query"]}
    if len(indexed) != len(report["per_query"]) or set(indexed) != {r["query_id"] for r in queries}:
        raise ValueError("重排问题集合不完整")
    rows = []
    for query in queries:
        row = indexed[query["query_id"]]
        if (
            row["candidate_sha256"] != query["candidate_sha256"]
            or row["paper_id"] != query["paper_id"]
            or row["eligible_for_primary_summary"] != query["eligible_for_primary_summary"]
        ):
            raise ValueError("逐题候选或评测资格不一致")
        refs, audit = highlight_references(
            qa_by_id[query["query_id"]], query["reference_sets"], paragraphs[row["paper_id"]]
        )
        result = dict(
            query_id=query["query_id"],
            paper_id=row["paper_id"],
            eligible_for_primary_summary=row["eligible_for_primary_summary"] and bool(refs),
            annotation_audit=audit,
        )
        allowed = {c["chunk_id"] for c in query["candidates"]}
        for name in ("bm25", "cross_encoder"):
            ids = row[name]["selected_ids"]
            if len(set(ids)) != len(ids) or not set(ids) <= allowed:
                raise ValueError("选中片段不属于固定候选")
            result[name] = dict(
                context=highlight_coverage(refs, [corpus[cid] for cid in ids], paragraphs[row["paper_id"]]),
                context_budget_units_used=row[name]["context_budget_units_used"],
            )
        rows.append(result)
    value = dict(
        metric="complete_alternative_annotated_highlight_set",
        **paired_summary(rows),
        questions=len(rows),
        paragraph_primary_questions=report["primary_questions"],
        rerank_report_sha256=digest((rerank_dir / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "次要指标，复用全部已冻结排序，没有重排调参或模型调用。",
            "句级指标只纳入可完整映射高亮证据的替代标注，不与段落指标直接比较分母。",
            "人工高亮仍不穷尽有效证据，不能代表回答正确率；映射失败不缩减为部分成功。",
        ],
        per_query=rows,
    )
    publish_new(output, value)
    return value


def main():
    parser = argparse.ArgumentParser(description="固定重排结果的 QASPER 人工高亮证据审计")
    for name in ("bundle", "dataset-dir", "rerank-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit_highlights(args.bundle, args.dataset_dir, args.rerank_dir, args.output)
    print(
        json.dumps(
            {k: result[k] for k in ("primary_questions", "methods", "transitions")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
