"""Post-hoc rank fusion of frozen independent and contextual retrieval results."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import (
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
)


def run(bundle, dataset_dir, experiment, output):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    protocol, original = read_json(experiment / "protocol.json"), read_json(experiment / "summary.json")
    if (
        summary["split"] != "dev"
        or protocol["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or original["protocol_sha256"] != fingerprint(protocol)
    ):
        raise ValueError("原实验身份不匹配")
    data = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for paper in data.values() for q in paper["qas"]}
    files = {}
    for q in queries:
        pid = q["paper_id"]
        if pid not in files:
            path = experiment / "papers" / f"{digest(pid.encode())}.json"
            record = read_json(path)
            if record["paper_id"] != pid or record["protocol_sha256"] != fingerprint(protocol):
                raise ValueError("逐论文结果身份不一致")
            files[pid] = {r["query_id"]: r for r in record["queries"]}
    configuration = dict(
        purpose="post_hoc_dev_exploration_not_preregistered",
        score="two_equal_weight_rrf_rank_lists",
        rrf_constant=60,
        per_list_limit=50,
        output_limit=50,
        source_summary_sha256=digest((experiment / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
    )
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "protocol.json", configuration)
    rows = []
    for q in queries:
        qid, pid = q["query_id"], q["paper_id"]
        frozen = files[pid][qid]
        ranks = frozen["rankings"]
        for key in ("bm25", "independent", "late_chunking", "rrf_independent"):
            if len(set(ranks[key])) != len(ranks[key]) or any(
                cid not in corpus or corpus[cid]["document_id"] != pid for cid in ranks[key]
            ):
                raise ValueError("冻结排名重复或跨论文")
        if ranks["bm25"] != [c["chunk_id"] for c in q["candidates"]]:
            raise ValueError("词面排名与冻结候选不一致")
        # Rank fusion does not see evidence labels.
        combined = rrf(ranks["independent"], ranks["late_chunking"])
        selected = {
            "independent": ranks["independent"],
            "fusion": combined,
            "rrf_independent": ranks["rrf_independent"],
            "rrf_fusion": rrf(ranks["bm25"], combined),
        }
        hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
        metrics = {}
        for name, ids in selected.items():
            metrics[name] = {}
            for k in (8, 50):
                chunks = [corpus[cid] for cid in ids[:k]]
                metrics[name][str(k)] = dict(
                    paragraph=coverage(q["reference_sets"], chunks, paragraphs[pid]),
                    highlight=highlight_coverage(hrefs, chunks, paragraphs[pid]),
                )
        rows.append(
            dict(
                query_id=qid,
                paper_id=pid,
                eligible=q["eligible_for_primary_summary"],
                highlight_eligible=q["eligible_for_primary_summary"] and bool(hrefs),
                rankings={k: v for k, v in selected.items()},
                metrics=metrics,
            )
        )
    comparisons = {}
    for field, eligible in (("paragraph", "eligible"), ("highlight", "highlight_eligible")):
        for prefix in ("", "rrf_"):
            for k in (8, 50):
                old, new = prefix + "independent", prefix + "fusion"
                pairs = [
                    dict(
                        query_id=r["query_id"],
                        paper_id=r["paper_id"],
                        eligible_for_primary_summary=r[eligible],
                        bm25=dict(context=r["metrics"][old][str(k)][field], context_budget_units_used=0),
                        cross_encoder=dict(
                            context=r["metrics"][new][str(k)][field], context_budget_units_used=0
                        ),
                    )
                    for r in rows
                ]
                compared = paired_summary(pairs)
                compared["methods"] = {
                    old: compared["methods"]["bm25"],
                    new: compared["methods"]["cross_encoder"],
                }
                for values in compared["methods"].values():
                    values.pop("mean_context_units")
                comparisons[f"{field}_{prefix}{k}"] = compared
    publish_new(output / "per-query.json", rows)
    result = dict(
        protocol_sha256=fingerprint(configuration),
        questions=len(rows),
        comparisons=comparisons,
        per_query_sha256=digest((output / "per-query.json").read_bytes()),
        limitations=[
            "看到验证结果后追加的事后融合探索，不是独立验证。",
            "融合排名而不是向量，仅使用冻结的各路前 50 候选。",
            "多项比较的区间未经多重校正，不证明回答质量提升。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="冻结排名事后融合")
    for name in ("bundle", "dataset-dir", "experiment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.bundle, args.dataset_dir, args.experiment, args.output)
    print(
        {
            name: {method: info["complete_context_count"] for method, info in comp["methods"].items()}
            for name, comp in result["comparisons"].items()
        }
    )


if __name__ == "__main__":
    main()
