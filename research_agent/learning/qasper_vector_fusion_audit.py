"""Recompute metrics, split isolation and endpoint rankings of vector fusion."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_context_vector_fusion import (
    SELECTION_PAPERS,
    choose_weight,
    train_paper_ids,
)
from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def audit_split(bundle, dataset_dir, experiment, baseline=None):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    if (
        summary["split"] != protocol["split"]
        or report["protocol_sha256"] != fingerprint(protocol)
        or protocol["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
    ):
        raise ValueError("实验或数据快照身份不匹配")
    raw = read_json(dataset_dir / f"qasper-{summary['split']}-v0.3.json")
    qas = {q["question_id"]: q for p in raw.values() for q in p["qas"]}
    qindex = {q["query_id"]: q for q in queries}
    selected = set(protocol["paper_ids"])
    if summary["split"] == "train" and protocol["paper_ids"] != train_paper_ids(list(raw), SELECTION_PAPERS):
        raise ValueError("训练论文没有按预定规则选择")
    if summary["split"] == "dev" and selected != set(raw):
        raise ValueError("验证论文不完整")
    expected = {q["query_id"] for q in queries if q["paper_id"] in selected}
    checked, counts, hcounts, audit_rows = set(), Counter(), Counter(), []
    hashes = {}
    for pid in protocol["paper_ids"]:
        path = experiment / "papers" / f"{digest(pid.encode())}.json"
        hashes[path.name] = digest(path.read_bytes())
        paper = read_json(path)
        if paper["paper_id"] != pid or paper["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("论文身份不一致")
        baseline_rows = {}
        if baseline is not None:
            prior = read_json(baseline / "papers" / f"{digest(pid.encode())}.json")
            baseline_rows = {r["query_id"]: r for r in prior["queries"]}
        for row in paper["queries"]:
            qid = row["query_id"]
            if qid in checked or qid not in expected:
                raise ValueError("问题重复或不在抽取的论文里")
            checked.add(qid)
            q = qindex[qid]
            if (
                row["paper_id"] != pid
                or q["paper_id"] != pid
                or row["eligible"] != q["eligible_for_primary_summary"]
            ):
                raise ValueError("问题论文或资格不一致")
            hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
            if row["highlight_eligible"] != (q["eligible_for_primary_summary"] and bool(hrefs)):
                raise ValueError("高亮资格不一致")
            ranks = row["rankings"]
            if set(ranks) != set(row["metrics"]):
                raise ValueError("排名与指标缺项")
            if baseline is not None:
                old = baseline_rows[qid]["rankings"]
                if ranks["1.0"] != old["independent"] or ranks["0.0"] != old["late_chunking"]:
                    raise ValueError("端点排名与基础实验不一致")
            for name, ids in ranks.items():
                if (
                    len(ids) > 50
                    or len(ids) != len(set(ids))
                    or any(cid not in corpus or corpus[cid]["document_id"] != pid for cid in ids)
                ):
                    raise ValueError("候选越界或跨论文")
                if name.startswith("rrf_"):
                    bm = [c["chunk_id"] for c in q["candidates"]]
                    if ids != rrf(bm, ranks[name[4:]]):
                        raise ValueError("RRF 结果无法重算")
                for k in (8, 50):
                    selected_chunks = [corpus[cid] for cid in ids[:k]]
                    p = coverage(q["reference_sets"], selected_chunks, paragraphs[pid])
                    h = highlight_coverage(hrefs, selected_chunks, paragraphs[pid])
                    if row["metrics"][name][str(k)] != {"paragraph": p, "highlight": h}:
                        raise ValueError("证据覆盖无法重算")
                    counts[(name, "paragraph", str(k))] += int(row["eligible"] and p["complete_any"])
                    hcounts[(name, "highlight", str(k))] += int(
                        row["highlight_eligible"] and h["complete_any"]
                    )
            audit_rows.append(row)
    if checked != expected or len(checked) != report["questions"]:
        raise ValueError("问题集合不完整")
    for counter in (counts, hcounts):
        for (name, field, k), value in counter.items():
            if report["counts"][name][field][k] != value:
                raise ValueError("汇总计数无法重算")
    if summary["split"] == "train":
        weight, scores = choose_weight(audit_rows)
        if weight != report["selected_weight"] or scores != report["train_highlight_at8_counts"]:
            raise ValueError("训练权重无法重算")
    return dict(
        split=summary["split"],
        papers=len(selected),
        questions=len(checked),
        protocol_sha256=fingerprint(protocol),
        summary_sha256=digest((experiment / "summary.json").read_bytes()),
        paper_file_sha256=hashes,
    )


def audit(train_bundle, dev_bundle, dataset_dir, train, dev, baseline, output):
    train_result = audit_split(train_bundle, dataset_dir, train)
    dev_result = audit_split(dev_bundle, dataset_dir, dev, baseline)
    tp, dp = read_json(train / "protocol.json"), read_json(dev / "protocol.json")
    base_protocol = read_json(baseline / "protocol.json")
    train_raw = json.loads((dataset_dir / "qasper-train-v0.3.json").read_bytes())
    dev_raw = json.loads((dataset_dir / "qasper-dev-v0.3.json").read_bytes())
    train_qids = {q["question_id"] for p in train_raw.values() for q in p["qas"]}
    dev_qids = {q["question_id"] for p in dev_raw.values() for q in p["qas"]}
    if (
        set(tp["paper_ids"]) & set(dp["paper_ids"])
        or set(train_raw) & set(dev_raw)
        or train_qids & dev_qids
        or dp["train_selection_sha256"] != train_result["summary_sha256"]
        or dp["source_protocol_sha256"] != fingerprint(base_protocol)
        or dp["selected_weight"] != read_json(train / "summary.json")["selected_weight"]
    ):
        raise ValueError("训练和验证隔离或选参绑定不一致")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        train=train_result,
        dev=dev_result,
        checks=[
            "paper_disjoint",
            "train_weight_recount",
            "candidate_source",
            "rrf_recount",
            "paragraph_highlight_recount",
            "dev_endpoint_exact_ranking",
        ],
        limitations=["仅核查排名及指标，不重新推理向量或证明标注穷尽。"],
        implementation_sha256=digest(Path(__file__).read_bytes()),
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="核验向量融合训练选择和验证记录")
    for name in ("train-bundle", "dev-bundle", "dataset-dir", "train", "dev", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.train_bundle, args.dev_bundle, args.dataset_dir, args.train, args.dev, args.baseline, args.output
    )
    print(
        {
            "status": result["status"],
            "train_questions": result["train"]["questions"],
            "dev_questions": result["dev"]["questions"],
        }
    )


if __name__ == "__main__":
    main()
