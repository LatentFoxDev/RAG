"""Post-hoc masked-label sensitivity on frozen TREC rankings; never trains a model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from research_agent.learning.corpus import load_corpus_dataset, read_json
from research_agent.learning.evaluate import ranking_metrics


def concordant_labels(beir_path: Path, nist_path: Path, ids: set[str], queries: set[str]) -> dict:
    raw = nist_path.read_bytes()
    if hashlib.md5(raw).hexdigest() != "8138424a59daea0aba751c8a891e5f54":
        raise ValueError("NIST 镜像文件与已记录的 MD5 不一致")
    nist = {}
    for line in raw.decode("utf-8").splitlines():
        query, _, cid, value = line.split()
        if (query, cid) in nist:
            raise ValueError("NIST 判断重复")
        nist[(query, cid)] = int(value)
    labels = {}
    with beir_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError("BEIR 判断表头不符")
        for item in reader:
            qid, cid, label = item["query-id"], item["corpus-id"], int(item["score"])
            if qid not in queries or cid not in ids or label not in (0, 1, 2):
                continue
            if (qid, cid) in labels:
                raise ValueError("BEIR 判断重复")
            if nist.get((qid, cid)) == label:
                labels[(qid, cid)] = label
    return labels


def compare_frozen(dataset, report: dict, full_labels: dict) -> dict:
    if (
        report.get("dataset_sha256") != dataset.fingerprint
        or report.get("corpus_sha256") != dataset.corpus_fingerprint
    ):
        raise ValueError("原始数据或报告的指纹不一致")
    ids = [chunk["id"] for chunk in dataset.chunks]
    positions = {cid: i for i, cid in enumerate(ids)}
    test_ids = {q["query_id"] for q in dataset.select("test")}
    if any(
        q not in test_ids or cid not in positions or value not in (0, 1, 2)
        for (q, cid), value in full_labels.items()
    ):
        raise ValueError("扩展判断不属于测试问题或固定语料")
    for qid in test_ids:
        for cid, old in dataset.judgments[qid].items():
            if old is not None and full_labels.get((qid, cid)) != old:
                raise ValueError("原始已知测试判断未包含在核验后的扩展集合")
    results = report.get("results")
    if not isinstance(results, dict) or not results:
        raise ValueError("报告没有方法结果")
    counts = Counter(full_labels.values())
    metrics_per_query = {}
    for method, result in results.items():
        k = result["k"]
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError("k 无效")
        rows = result["per_query"]
        if len(rows) != len(test_ids) or {r["query_id"] for r in rows} != test_ids:
            raise ValueError("逐题排名与测试问题不一致")
        method_rows = []
        for row in rows:
            qid = row["query_id"]
            if row["split"] != "test" or row["group_id"] != dataset.groups[qid]:
                raise ValueError("测试划分或来源组不一致")
            ranked = row["ranking"]
            rank_ids = [r["chunk_id"] for r in ranked]
            if (
                len(rank_ids) > k
                or len(set(rank_ids)) != len(rank_ids)
                or any(cid not in positions for cid in rank_ids)
            ):
                raise ValueError("冻结排名无效")
            old = dataset.judgments[qid]
            if any(item.get("label") != old.get(item["chunk_id"]) for item in ranked):
                raise ValueError("原始排名标签与数据集不一致")
            restored = {cid: value for (q, cid), value in full_labels.items() if q == qid}
            old_pos = sum(value is not None and value > 0 for value in old.values())
            new_pos = sum(value > 0 for value in restored.values())
            old_metrics = (
                ranking_metrics([old.get(cid) or 0 for cid in ids], [positions[cid] for cid in rank_ids], k)
                if old_pos
                else None
            )
            new_metrics = (
                ranking_metrics(
                    [restored.get(cid) or 0 for cid in ids], [positions[cid] for cid in rank_ids], k
                )
                if new_pos
                else None
            )
            if (
                (old_metrics is None) != (row["metrics"] is None)
                or old_metrics is not None
                and any(
                    not math.isclose(value, row["metrics"][name], abs_tol=1e-12, rel_tol=1e-9)
                    for name, value in old_metrics.items()
                )
            ):
                raise ValueError("原始指标无法从排名和旧标签重算")
            method_rows.append(
                {
                    "query_id": qid,
                    "group_id": row["group_id"],
                    "known_positive_old": old_pos,
                    "known_positive_restored": new_pos,
                    "judged_top_k_old": sum(cid in old and old[cid] is not None for cid in rank_ids),
                    "judged_top_k_restored": sum(cid in restored for cid in rank_ids),
                    "old_metrics": old_metrics,
                    "restored_metrics": new_metrics,
                }
            )
        metrics_per_query[method] = method_rows
    summary = {}
    for method, rows in metrics_per_query.items():
        k = results[method]["k"]
        common = [r for r in rows if r["old_metrics"] is not None and r["restored_metrics"] is not None]
        expanded = [r for r in rows if r["restored_metrics"] is not None]

        def macro(items, field):
            return (
                {
                    name: sum(r[field][name] for r in items) / len(items)
                    for name in (f"recall@{k}", f"mrr@{k}", f"ndcg@{k}")
                }
                if items
                else None
            )

        summary[method] = {
            "common_queries": len(common),
            "old_common_macro": macro(common, "old_metrics"),
            "restored_common_macro": macro(common, "restored_metrics"),
            "restored_scored_queries": len(expanded),
            "restored_all_macro": macro(expanded, "restored_metrics"),
            "judged_top_k_old": sum(r["judged_top_k_old"] for r in rows),
            "judged_top_k_restored": sum(r["judged_top_k_restored"] for r in rows),
            "top_k_slots": k * len(rows),
        }
    return {
        "kind": "posthoc_same_rankings_restored_concordant_labels",
        "dataset_sha256": dataset.fingerprint,
        "corpus_sha256": dataset.corpus_fingerprint,
        "test_queries": len(test_ids),
        "restored_label_counts": dict(sorted(counts.items())),
        "summary": summary,
        "per_query": metrics_per_query,
        "warnings": [
            "固定排名与模型不变，恢复在抽样语料内的 BEIR/NIST 一致判断，仅作事后敏感性分析，不能作为独立测试或调参依据。",
            "重新加入的判断跨来源分区，原分组隔离被破坏；原始主题和文献存在高度依赖，不计算独立样本置信区间。",
            "未判断依然不是负例；NDCG/MRR 将未知按零增益估计，Recall 只覆盖已知证据。",
            "TREC 判断针对论文文档；排序输入为标题和摘要，不是正文证据核验或官方整库得分。",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="在相同冻结排名上分析被屏蔽判断的影响")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--beir-qrels", required=True)
    parser.add_argument("--nist-qrels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        dataset = load_corpus_dataset(args.dataset)
        report = read_json(Path(args.report))
        labels = concordant_labels(
            Path(args.beir_qrels),
            Path(args.nist_qrels),
            {x["id"] for x in dataset.chunks},
            {q["query_id"] for q in dataset.select("test")},
        )
        result = compare_frozen(dataset, report, labels)
        result["inputs_sha256"] = {
            name: hashlib.sha256(Path(getattr(args, name)).read_bytes()).hexdigest()
            for name in ("report", "beir_qrels", "nist_qrels")
        }
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"标签敏感性分析失败：{exc}\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
