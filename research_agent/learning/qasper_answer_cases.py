"""Prepare all observed development-set reranking improvements for qualitative QA."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json


def prepare(bundle, dataset_dir, rerank, audit_dir, sample_output, retrieval_output):
    summary, corpus, queries, _ = load_bundle(bundle, dataset_dir)
    protocol, report = read_json(rerank / "protocol.json"), read_json(rerank / "summary.json")
    verified = read_json(audit_dir / "verification.json")
    if (
        summary["split"] != "dev"
        or report["protocol_sha256"] != fingerprint(protocol)
        or report["per_query_sha256"] != digest((rerank / "per-query.json").read_bytes())
        or verified["status"] != "passed"
        or verified["summary_sha256"] != digest((rerank / "summary.json").read_bytes())
    ):
        raise ValueError("开发集重排结果没有通过身份核验")
    index = {q["query_id"]: q for q in queries}
    chosen = []
    for r in read_json(rerank / "per-query.json"):
        old, new = (r["metrics"][x]["context"]["highlight"]["complete_any"] for x in ("1.0", "0.5"))
        if r["highlight_eligible"] and not old and new:
            chosen.append(r)
    if len(chosen) != 3 or len({r["paper_id"] for r in chosen}) != 3:
        raise ValueError("已知开发集差异案例集合与冻结实验不一致")
    sample_output.mkdir(parents=True, exist_ok=False)
    sample = dict(
        split="dev",
        dataset_sha256=summary["dataset_sha256"],
        count=len(chosen),
        papers=[dict(paper_id=r["paper_id"], query_id=r["query_id"]) for r in chosen],
        selection="all_dev_highlight_context_improved_after_shared_crossencoder",
        source_rerank_sha256=digest((rerank / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitation="结果已知后选择，非代表性样本，不可与独立测试样本合并估计效果。",
    )
    publish_new(sample_output / "sample.json", sample)
    retrieval_output.mkdir(parents=True, exist_ok=False)
    config = dict(
        sample_sha256=digest((sample_output / "sample.json").read_bytes()),
        source_rerank_sha256=digest((rerank / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        source="already_frozen_1.0_and_0.5_contexts_posthoc_dev_cases",
    )
    publish_new(retrieval_output / "protocol.json", config)
    prepared = []
    for row in chosen:
        q = index[row["query_id"]]
        arms = {}
        for arm, method in (("independent", "1.0"), ("fusion", "0.5")):
            ids = row["metrics"][method]["selected_ids"]
            arms[arm] = dict(
                selected=[
                    {
                        k: corpus[cid][k]
                        for k in (
                            "id",
                            "document_id",
                            "paragraph_id",
                            "title",
                            "text",
                            "locator",
                            "start",
                            "end",
                        )
                    }
                    for cid in ids
                ],
                context_units=row["metrics"][method]["context_budget_units_used"],
            )
        prepared.append(
            dict(query_id=q["query_id"], paper_id=q["paper_id"], question=q["question"], arms=arms)
        )
    publish_new(retrieval_output / "prepared.json", prepared)
    result = dict(
        protocol_sha256=fingerprint(config),
        questions=len(prepared),
        prepared_sha256=digest((retrieval_output / "prepared.json").read_bytes()),
        limitation="事后选择开发集差异案例，仅用于查看答案和证据，不代表总体。",
    )
    publish_new(retrieval_output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="准备已有开发集差异案例的问答上下文")
    for name in ("bundle", "dataset-dir", "rerank", "audit-dir", "sample-output", "retrieval-output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(
        prepare(
            args.bundle,
            args.dataset_dir,
            args.rerank,
            args.audit_dir,
            args.sample_output,
            args.retrieval_output,
        )
    )


if __name__ == "__main__":
    main()
