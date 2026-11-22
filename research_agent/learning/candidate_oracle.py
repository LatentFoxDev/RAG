"""Retrospective, known-judgment upper bounds for a frozen reranking pool.

Uses the evaluation labels and is therefore a diagnostic, never a model or a
deployable ranker. Unjudged documents remain unknown, despite zero-gain metric
estimation. No dataset, pool, model or original report is edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from research_agent.learning.compare_bootstrap import _validate_ablation
from research_agent.learning.corpus import canonical_hash, load_corpus_dataset, read_json
from research_agent.learning.evaluate import ranking_metrics


def diagnose(dataset, report: dict) -> dict:
    if (
        not isinstance(report, dict)
        or report.get("experiment") != "fixed_hybrid_candidate_reranker_feature_ablation"
    ):
        raise ValueError("仅接受固定候选的重排特征消融报告")
    _validate_ablation(report)
    if (
        report.get("dataset_sha256") != dataset.fingerprint
        or report.get("corpus_sha256") != dataset.corpus_fingerprint
    ):
        raise ValueError("数据集或语料与报告指纹不一致")
    results = report["results"]
    k = report["k"]
    limit = report["retrieval"]["rerank_limit"]
    all_ids = [row["id"] for row in dataset.chunks]
    positions = {chunk_id: index for index, chunk_id in enumerate(all_ids)}
    test = {row["query_id"]: row for row in dataset.select("test")}
    pools = report["test_candidate_pools"]
    if set(pools) != set(test) or report.get("test_candidate_pools_sha256") != canonical_hash(pools):
        raise ValueError("测试候选池与测试问题或指纹不一致")
    rankings = {}
    for method, result in results.items():
        rows = result["per_query"]
        rankings[method] = {row["query_id"]: row for row in rows}
        if len(rankings[method]) != len(rows) or set(rankings[method]) != set(test):
            raise ValueError("方法的测试问题重复或不一致")
    output = []
    for qid in sorted(test):
        pool = pools[qid]
        if (
            not isinstance(pool, list)
            or len(pool) != len(set(pool))
            or any(chunk_id not in positions for chunk_id in pool)
        ):
            raise ValueError("候选池含重复或未知片段")
        eligible = pool[:limit]
        labels = dataset.judgments[qid]
        known_positives = {cid for cid, value in labels.items() if value is not None and value > 0}
        scores = [labels.get(cid) or 0.0 for cid in all_ids]
        # Test labels determine this ordering: it cannot be used for inference.
        ideal = sorted(eligible, key=lambda cid: (-float(labels.get(cid) or 0.0), cid))
        oracle = ranking_metrics(scores, [positions[cid] for cid in ideal], k) if known_positives else None
        actual = {}
        for method, indexed in rankings.items():
            row = indexed[qid]
            if row.get("group_id") != dataset.groups[qid] or row.get("split") != "test":
                raise ValueError("评测问题的分组或划分不一致")
            ranked = row["ranking"]
            ids = [item["chunk_id"] for item in ranked]
            if any(item.get("label") != labels.get(item["chunk_id"]) for item in ranked):
                raise ValueError("报告标签与数据集不一致")
            measured = (
                ranking_metrics(scores, [positions[cid] for cid in ids], k) if known_positives else None
            )
            if (measured is None) != (row.get("metrics") is None) or (
                measured is not None
                and any(
                    not isinstance(row["metrics"].get(key), (int, float))
                    or not math.isclose(row["metrics"][key], value, rel_tol=1e-9, abs_tol=1e-12)
                    for key, value in measured.items()
                )
            ):
                raise ValueError("报告指标与标签及排名不一致")
            if measured is not None and any(measured[key] > oracle[key] + 1e-12 for key in measured):
                raise ValueError("实际结果超过固定候选的已知标签理想排序，请检查报告")
            actual[method] = {
                "metrics": measured,
                "oracle_gap": {key: max(0.0, oracle[key] - value) for key, value in measured.items()}
                if measured is not None
                else None,
            }
        output.append(
            {
                "query_id": qid,
                "group_id": dataset.groups[qid],
                "known_relevant": len(known_positives),
                "candidate_count": len(eligible),
                "candidate_unjudged": sum(labels.get(cid) is None for cid in eligible),
                "candidate_known_relevant": len(known_positives.intersection(eligible)),
                "oracle_metrics": oracle,
                "methods": actual,
            }
        )
    scored = [row for row in output if row["oracle_metrics"] is not None]
    names = (f"ndcg@{k}", f"mrr@{k}", f"recall@{k}")

    def mean(values):
        return sum(values) / len(values) if values else None

    return {
        "schema_version": 1,
        "kind": "retrospective_known_label_candidate_oracle",
        "dataset_sha256": dataset.fingerprint,
        "corpus_sha256": dataset.corpus_fingerprint,
        "dataset_provenance": dataset.provenance,
        "embedding_source": report.get("embedding_source"),
        "test_candidate_pools_sha256": report["test_candidate_pools_sha256"],
        "k": k,
        "rerank_limit": limit,
        "scored_queries": len(scored),
        "unscored_queries_without_known_relevant": len(output) - len(scored),
        "macro_query_oracle": {name: mean([row["oracle_metrics"][name] for row in scored]) for name in names},
        "macro_query_methods": {
            method: {
                name: {
                    "actual": mean([row["methods"][method]["metrics"][name] for row in scored]),
                    "oracle_gap": mean([row["methods"][method]["oracle_gap"][name] for row in scored]),
                }
                for name in names
            }
            for method in results
        },
        "per_query": output,
        "warnings": [
            "该排序直接使用测试集已知标签，只能事后诊断，不得作为线上模型、训练结果或可达到的性能。",
            "上界仅针对当前固定候选、已知标签及零增益估计；未知候选不等于负例，真实相关性上界未知。",
            "未进入重排候选的已知证据无法由重排序找回；指标差不能证明任何方法能够填补这一差距。",
            "结果不可用于反复调整测试集参数，来源组少和标签不完全也限制解释。",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="基于已知测试标签诊断固定重排候选的理论排序上限")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--report", required=True, help="固定候选特征消融报告；不会被修改")
    parser.add_argument("--output", required=True, help="新 JSON 文件；拒绝覆盖")
    args = parser.parse_args()
    try:
        report_path = Path(args.report)
        original_bytes = report_path.read_bytes()
        report = read_json(report_path)
        result = diagnose(load_corpus_dataset(args.dataset), report)
        if report_path.read_bytes() != original_bytes:
            raise ValueError("分析期间原报告发生变化")
        result["ablation_report_sha256"] = hashlib.sha256(original_bytes).hexdigest()
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(2, f"候选上界分析失败：{exc}\n")
    print(json.dumps({"scored_queries": result["scored_queries"], "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
