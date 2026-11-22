"""Recompute frozen context-embedding results and export paired error cases."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def audit(bundle, dataset_dir, experiment, output):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    if (
        summary["split"] != "dev"
        or protocol["split"] != "dev"
        or protocol["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or report["protocol_sha256"] != fingerprint(protocol)
        or report["papers"] != summary["papers"]
        or report["questions"] != len(queries)
    ):
        raise ValueError("实验身份或完整性不匹配")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {qa["question_id"]: qa for paper in raw.values() for qa in paper["qas"]}
    qindex = {q["query_id"]: q for q in queries}
    papers = {}
    chunk_counts = {}
    for chunk in corpus.values():
        pid = chunk["document_id"]
        chunk_counts[pid] = chunk_counts.get(pid, 0) + 1
    for q in queries:
        papers.setdefault(q["paper_id"], set()).add(q["query_id"])
    output.mkdir(parents=True, exist_ok=False)
    transitions = {
        key: {"improved": [], "regressed": []}
        for key in ("dense_paragraph", "dense_highlight", "rrf_paragraph", "rrf_highlight")
    }
    counts = {}
    first_known_paragraph = {}
    checked = set()
    file_hashes = {}
    for pid, qids in papers.items():
        path = experiment / "papers" / f"{digest(pid.encode())}.json"
        file_hashes[path.name] = digest(path.read_bytes())
        saved = read_json(path)
        if saved["paper_id"] != pid or saved["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("逐论文身份不匹配")
        if len(saved["queries"]) != len(qids) or {q["query_id"] for q in saved["queries"]} != qids:
            raise ValueError("逐论文问题集合不匹配")
        for row in saved["queries"]:
            qid = row["query_id"]
            if qid in checked or row["paper_id"] != pid:
                raise ValueError("问题重复或论文身份错误")
            checked.add(qid)
            query = qindex[qid]
            refs = query["reference_sets"]
            known_paragraphs = {p for ref in refs for group in ref["paragraph_alternatives"] for p in group}
            hrefs, _ = highlight_references(qas[qid], refs, paragraphs[pid])
            if row["eligible"] != query["eligible_for_primary_summary"] or row["highlight_eligible"] != (
                query["eligible_for_primary_summary"] and bool(hrefs)
            ):
                raise ValueError("汇总资格不匹配")
            rankings = row["rankings"]
            names = ("bm25", "independent", "late_chunking", "rrf_independent", "rrf_late_chunking")
            if set(rankings) != set(names):
                raise ValueError("缺少排名")
            for name, ids in rankings.items():
                if name in {"independent", "late_chunking"} and len(ids) != min(50, chunk_counts[pid]):
                    raise ValueError("向量排名候选数不完整")
                if (
                    len(ids) > 50
                    or len(set(ids)) != len(ids)
                    or any(cid not in corpus or corpus[cid]["document_id"] != pid for cid in ids)
                ):
                    raise ValueError("排名越界或跨论文")
                if row["eligible"]:
                    rank = next(
                        (
                            i
                            for i, cid in enumerate(ids, 1)
                            if corpus[cid]["paragraph_id"] in known_paragraphs
                        ),
                        None,
                    )
                    stats = first_known_paragraph.setdefault(
                        name, {"queries": 0, "hit8": 0, "hit50": 0, "reciprocal_rank_sum": 0.0}
                    )
                    stats["queries"] += 1
                    stats["hit8"] += int(rank is not None and rank <= 8)
                    stats["hit50"] += int(rank is not None)
                    stats["reciprocal_rank_sum"] += 1 / rank if rank is not None else 0
                for k in (8, 50):
                    selected = [corpus[cid] for cid in ids[:k]]
                    for label, actual in (
                        ("metrics", coverage(refs, selected, paragraphs[pid])),
                        ("highlights", highlight_coverage(hrefs, selected, paragraphs[pid])),
                    ):
                        if actual != row[label][name][str(k)]:
                            raise ValueError("逐题覆盖无法重算")
                        eligible = row["eligible"] if label == "metrics" else row["highlight_eligible"]
                        key = (label, name, str(k))
                        counts[key] = counts.get(key, 0) + int(eligible and actual["complete_any"])
            if rankings["bm25"] != [candidate["chunk_id"] for candidate in query["candidates"]]:
                raise ValueError("BM25 固定候选被改变")
            for method in ("independent", "late_chunking"):
                if rankings["rrf_" + method] != rrf(rankings["bm25"], rankings[method]):
                    raise ValueError("RRF 无法重算")
            for prefix, kind in (("", "dense"), ("rrf_", "rrf")):
                for field, label, eligible in (
                    ("metrics", "paragraph", row["eligible"]),
                    ("highlights", "highlight", row["highlight_eligible"]),
                ):
                    if not eligible:
                        continue
                    before = row[field][prefix + "independent"]["8"]["complete_any"]
                    after = row[field][prefix + "late_chunking"]["8"]["complete_any"]
                    if before != after:
                        transitions[f"{kind}_{label}"]["improved" if after else "regressed"].append(
                            dict(
                                query_id=qid,
                                paper_id=pid,
                                question=query["question"],
                                known_evidence_paragraph_ids=sorted(known_paragraphs),
                                independent_ids=rankings[prefix + "independent"][:8],
                                late_ids=rankings[prefix + "late_chunking"][:8],
                                review_status="pending_not_human_adjudicated",
                            )
                        )
    if checked != set(qindex):
        raise ValueError("实验未覆盖全部问题")
    for (field, name, k), value in counts.items():
        target = "complete_evidence_counts" if field == "metrics" else "complete_highlight_counts"
        if report[target][name][k] != value:
            raise ValueError("汇总计数无法重算")
    result = dict(
        status="passed",
        questions=len(checked),
        papers=len(papers),
        input_summary_sha256=digest((experiment / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        paper_file_sha256=file_hashes,
        first_known_evidence_paragraph=first_known_paragraph,
        transitions={
            k: {direction: len(cases) for direction, cases in v.items()} for k, v in transitions.items()
        },
        limitations=[
            "仅重算已有排名与覆盖，不重新推理或人工确认未标注证据。",
            "首次命中已标注段落仅说明片段来自该段落，不保证片段覆盖关键高亮。",
        ],
    )
    publish_new(output / "verification.json", result)
    publish_new(output / "review-cases.json", transitions)
    return result


def main():
    parser = argparse.ArgumentParser(description="重算上下文编码实验并导出退步案例")
    for name in ("bundle", "dataset-dir", "experiment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.bundle, args.dataset_dir, args.experiment, args.output)["transitions"])


if __name__ == "__main__":
    main()
