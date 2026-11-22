"""Post-hoc candidate-depth sensitivity using frozen, already verified rankings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json

DEPTHS = (8, 16, 32, 50)
METHODS = ("independent", "late_chunking", "rrf_independent", "rrf_late_chunking")


def evaluate(bundle, dataset_dir, experiment, audit_dir, output):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    verified = read_json(audit_dir / "verification.json")
    if (
        summary["split"] != "dev"
        or fingerprint(protocol) != report["protocol_sha256"]
        or verified["status"] != "passed"
        or verified["input_summary_sha256"] != digest((experiment / "summary.json").read_bytes())
    ):
        raise ValueError("实验数据未通过身份检查")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for paper in raw.values() for q in paper["qas"]}
    papers, rows = {}, []
    for q in queries:
        pid, qid = q["paper_id"], q["query_id"]
        if pid not in papers:
            path = experiment / "papers" / f"{digest(pid.encode())}.json"
            if verified["paper_file_sha256"].get(path.name) != digest(path.read_bytes()):
                raise ValueError("逐论文输入与核验记录不一致")
            saved = read_json(path)
            papers[pid] = {r["query_id"]: r for r in saved["queries"]}
        row = papers[pid][qid]
        hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
        scores = {}
        for method in METHODS:
            ids = row["rankings"][method]
            if len(set(ids)) != len(ids) or any(
                c not in corpus or corpus[c]["document_id"] != pid for c in ids
            ):
                raise ValueError("候选不属于指定论文")
            scores[method] = {}
            for k in DEPTHS:
                chunks = [corpus[cid] for cid in ids[:k]]
                scores[method][str(k)] = dict(
                    paragraph=coverage(q["reference_sets"], chunks, paragraphs[pid])["complete_any"],
                    highlight=highlight_coverage(hrefs, chunks, paragraphs[pid])["complete_any"],
                )
        rows.append(
            dict(
                query_id=qid,
                paper_id=pid,
                eligible=q["eligible_for_primary_summary"],
                highlight_eligible=q["eligible_for_primary_summary"] and bool(hrefs),
                scores=scores,
            )
        )
    counts = defaultdict(dict)
    for method in METHODS:
        for metric, eligibility in (("paragraph", "eligible"), ("highlight", "highlight_eligible")):
            counts[method][metric] = {
                str(k): sum(r["scores"][method][str(k)][metric] for r in rows if r[eligibility])
                for k in DEPTHS
            }
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "per-query.json", rows)
    result = dict(
        questions=len(rows),
        paragraph_eligible=sum(r["eligible"] for r in rows),
        highlight_eligible=sum(r["highlight_eligible"] for r in rows),
        counts=dict(counts),
        depths=list(DEPTHS),
        source_protocol_sha256=fingerprint(protocol),
        per_query_sha256=digest((output / "per-query.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "事后开发集候选深度探索；未测重排、最终上下文预算或回答质量。",
            "已标注完整证据指标不是穷尽的相关性判断。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="已冻结排名的候选深度分析")
    for name in ("bundle", "dataset-dir", "experiment", "audit-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(evaluate(args.bundle, args.dataset_dir, args.experiment, args.audit_dir, args.output)["counts"])


if __name__ == "__main__":
    main()
