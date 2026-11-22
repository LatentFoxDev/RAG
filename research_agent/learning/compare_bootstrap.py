"""Paired, source-group bootstrap for methods in one frozen corpus evaluation report.

This command only compares results already present in the *same* report; it does
not rerun retrieval or inspect / modify labels, models, or working data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path


def _quantile(values: list[float], probability: float) -> float:
    position = (len(values) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _rows(result: dict, metric: str) -> dict:
    rows = result.get("per_query")
    if not isinstance(rows, list) or not rows:
        raise ValueError("方法必须包含非空逐题结果")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("逐题结果格式无效")
        qid, group, split = row.get("query_id"), row.get("group_id"), row.get("split")
        if not all(isinstance(v, str) and v for v in (qid, group, split)) or qid in indexed:
            raise ValueError("问题 ID、组及划分必须完整，问题 ID 不能重复")
        known_relevant = row.get("known_relevant")
        if type(known_relevant) is not int or known_relevant < 0:
            raise ValueError("逐题 known_relevant 必须为非负整数")
        if "metrics" not in row:
            raise ValueError("逐题结果必须显式包含 metrics")
        metrics = row["metrics"]
        if (metrics is None) != (known_relevant == 0):
            raise ValueError("逐题 metrics 与 known_relevant 不一致：仅零已知正例可不评分")
        value = None
        if metrics is not None:
            if not isinstance(metrics, dict) or metric not in metrics:
                raise ValueError(f"逐题结果缺少指标 {metric}")
            value = metrics[metric]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("指标必须为有限的 0 到 1 数值")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("指标必须为有限的 0 到 1 数值")
        indexed[qid] = (group, split, value, known_relevant)
    return indexed


def _validate_ablation(report: dict) -> None:
    """Fail closed for incomplete or inconsistent fixed-candidate ablation reports."""
    from research_agent.learning.ablation import MASKS
    from research_agent.learning.corpus import canonical_hash
    from research_agent.learning.model import JOINT_FEATURE_NAMES, validate_retrieval_policy

    if report.get("experiment") != "fixed_hybrid_candidate_reranker_feature_ablation":
        raise ValueError("未知消融实验类型")
    validate_retrieval_policy(report.get("retrieval"))
    if report["retrieval"]["embedding"] is None:
        raise ValueError("消融报告缺少 Embedding 配置")
    if (
        report.get("selection")
        != "each variant: validation NDCG then MRR then smaller C; test after all selections"
    ):
        raise ValueError("消融报告缺少验证集选参及测试冻结声明")
    variants, results, pools, queries = (
        report.get("variants"),
        report.get("results"),
        report.get("test_candidate_pools"),
        report.get("queries"),
    )
    if not all(isinstance(value, dict) for value in (variants, results, pools)) or not isinstance(
        queries, list
    ):
        raise ValueError("消融报告缺少变体、测试结果、候选池或划分")
    if set(variants) != set(MASKS) or set(results) != set(MASKS):
        raise ValueError("消融报告变体不完整")
    if report.get("test_candidate_pools_sha256") != canonical_hash(pools):
        raise ValueError("消融报告的固定候选池哈希不一致")
    if any(
        not isinstance(q, dict) or not isinstance(q.get("query_id"), str) or not q["query_id"]
        for q in queries
    ):
        raise ValueError("消融报告问题清单无效")
    test = {q["query_id"]: q for q in queries if q.get("split") == "test"}
    val = {q["query_id"]: q for q in queries if q.get("split") == "val"}
    if (
        len({q["query_id"] for q in queries}) != len(queries)
        or not test
        or not val
        or set(pools) != set(test)
        or any(q.get("split") not in {"train", "val", "test"} for q in queries)
    ):
        raise ValueError("消融报告测试划分与候选池不一致")
    k = report.get("k")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("消融报告 k 无效")
    rerank_limit = report["retrieval"]["rerank_limit"]
    for qid, pool in pools.items():
        if not isinstance(pool, list) or any(not isinstance(cid, str) or not cid for cid in pool):
            raise ValueError("消融候选池无效")
        if len(pool) > 200 or len(set(pool)) != len(pool):
            raise ValueError("消融候选池含重复或过多候选")
    for name, mask in MASKS.items():
        variant = variants[name]
        if not isinstance(variant, dict) or variant.get("test") != results[name]:
            raise ValueError("消融变体与测试结果不一致")
        if variant.get("removed_features") != list(mask) or variant.get("retained_features") != [
            feature for feature in JOINT_FEATURE_NAMES if feature not in mask
        ]:
            raise ValueError("消融特征掩码无效")
        candidates = variant.get("validation_candidates")
        c = variant.get("selected_C")
        if (
            isinstance(c, bool)
            or not isinstance(c, (int, float))
            or not math.isfinite(c)
            or c <= 0
            or not isinstance(candidates, list)
            or not candidates
            or not any(
                isinstance(item, dict) and item.get("C") == c and isinstance(item.get("validation"), dict)
                for item in candidates
            )
            or not isinstance(variant.get("validation"), dict)
        ):
            raise ValueError("消融报告缺少验证集选参记录")
        scored = []
        for item in candidates:
            if not isinstance(item, dict):
                raise ValueError("验证集候选配置无效")
            strength, metrics = item.get("C"), item.get("validation")
            if (
                isinstance(strength, bool)
                or not isinstance(strength, (int, float))
                or not math.isfinite(strength)
                or strength <= 0
                or not isinstance(metrics, dict)
            ):
                raise ValueError("验证集候选配置无效")
            ndcg, mrr = metrics.get(f"ndcg@{k}"), metrics.get(f"mrr@{k}")
            if any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or not 0 <= v <= 1
                for v in (ndcg, mrr)
            ):
                raise ValueError("验证集选参指标无效")
            scored.append(((ndcg, mrr, -strength), strength, metrics))
        _, expected_c, expected_metrics = max(scored, key=lambda row: row[0])
        validation = variant["validation"]
        val_rows = validation.get("per_query")
        if (
            c != expected_c
            or validation.get("macro_query") != expected_metrics
            or validation.get("k") != k
            or not isinstance(val_rows, list)
            or len(val_rows) != len(val)
            or {r.get("query_id") for r in val_rows if isinstance(r, dict)} != set(val)
            or any(
                r.get("split") != "val" or r.get("group_id") != val[r["query_id"]].get("group_id")
                for r in val_rows
            )
        ):
            raise ValueError("消融结果不符合验证集选参规则")
        result = results[name]
        if (
            not isinstance(result, dict)
            or result.get("k") != k
            or not isinstance(result.get("per_query"), list)
        ):
            raise ValueError("消融测试结果无效")
        rows = result["per_query"]
        if len(rows) != len(test) or {row.get("query_id") for row in rows if isinstance(row, dict)} != set(
            test
        ):
            raise ValueError("消融测试题与冻结划分不一致")
        for row in rows:
            qid = row["query_id"]
            if row.get("split") != "test" or row.get("group_id") != test[qid].get("group_id"):
                raise ValueError("消融测试分组不一致")
            ranking = row.get("ranking")
            if not isinstance(ranking, list) or any(not isinstance(item, dict) for item in ranking):
                raise ValueError("消融测试排名无效")
            ids = [item.get("chunk_id") for item in ranking]
            if (
                len(ids) != min(k, len(pools[qid][:rerank_limit]))
                or any(not isinstance(cid, str) or not cid for cid in ids)
                or len(ids) != len(set(ids))
                or any(cid not in pools[qid][:rerank_limit] for cid in ids)
            ):
                raise ValueError("消融排名不属于同一固定候选池")


def compare_methods(
    report: dict, baseline: str, candidate: str, metric: str, *, seed: int = 42, samples: int = 2000
) -> dict:
    """Resample groups with replacement; average within group, then across groups.

    Returns candidate - baseline. A query lacking known positives is omitted from
    both sides. It is an error for the methods to disagree on query membership,
    group, split, known positive count or eligibility.
    """
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed 必须为 0 至 2^32-1 的整数")
    if type(samples) is not int or not 100 <= samples <= 10000:
        raise ValueError("重采样次数必须为 100 至 10000")
    if not isinstance(report, dict) or report.get("scope") != "full-corpus-retrieval-pooled-judgments":
        raise ValueError("仅支持完整语料检索评测报告")
    for key in ("dataset_sha256", "corpus_sha256"):
        value = report.get(key)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
            raise ValueError(f"{key} 必须是 64 位十六进制 SHA-256")
    results = report.get("results")
    if (
        not isinstance(results, dict)
        or baseline == candidate
        or baseline not in results
        or candidate not in results
    ):
        raise ValueError("请选择同一报告中两个不同且存在的方法")
    if "experiment" in report:
        _validate_ablation(report)
    first, second = results[baseline], results[candidate]
    if not isinstance(first, dict) or not isinstance(second, dict) or first.get("k") != second.get("k"):
        raise ValueError("两个方法的 k 必须一致")
    k = first.get("k")
    if type(k) is not int or k < 1 or metric not in {f"ndcg@{k}", f"mrr@{k}", f"recall@{k}"}:
        raise ValueError("指标须为报告 k 对应的 ndcg、mrr 或 recall")
    left, right = _rows(first, metric), _rows(second, metric)
    if left.keys() != right.keys():
        raise ValueError("两种方法的问题集合不同，不能配对比较")
    grouped = defaultdict(list)
    omitted = 0
    for qid in sorted(left):
        lg, ls, lv, ln = left[qid]
        rg, rs, rv, rn = right[qid]
        if (lg, ls, ln) != (rg, rs, rn) or (lv is None) != (rv is None):
            raise ValueError("两种方法的来源分组、划分或已标注正例不一致")
        if lv is None:
            omitted += 1
            continue
        grouped[lg].append((float(lv), float(rv)))
    if len(grouped) < 2:
        raise ValueError("有效来源组不足两个，不能计算分组 bootstrap 区间")
    if len(grouped) * samples > 5_000_000:
        raise ValueError("来源组数量与采样次数的乘积超过 500 万，请降低 --samples")
    pairs = [
        (sum(a for a, _ in rows) / len(rows), sum(b for _, b in rows) / len(rows))
        for _, rows in sorted(grouped.items())
    ]
    differences = [b - a for a, b in pairs]
    n = len(pairs)
    rng = random.Random(seed)
    bootstrap = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    provenance = report.get("provenance")
    embedding_source = report.get("embedding_source")
    dataset_kind = provenance.get("kind") if isinstance(provenance, dict) else None
    embedding_kind = embedding_source.get("kind") if isinstance(embedding_source, dict) else None
    return {
        "schema_version": 1,
        "method": "paired_source_group_percentile_bootstrap",
        "baseline": baseline,
        "candidate": candidate,
        "metric": metric,
        "k": k,
        "seed": seed,
        "bootstrap_samples": samples,
        "scored_queries": sum(len(rows) for rows in grouped.values()),
        "omitted_queries_without_known_relevant": omitted,
        "source_groups": n,
        "baseline_group_macro": sum(a for a, _ in pairs) / n,
        "candidate_group_macro": sum(b for _, b in pairs) / n,
        "difference_candidate_minus_baseline": sum(differences) / n,
        "percentile_95_interval": [_quantile(bootstrap, 0.025), _quantile(bootstrap, 0.975)],
        "group_outcomes": {
            "candidate_higher": sum(d > 0 for d in differences),
            "equal": sum(d == 0 for d in differences),
            "candidate_lower": sum(d < 0 for d in differences),
        },
        "dataset_sha256": report.get("dataset_sha256"),
        "corpus_sha256": report.get("corpus_sha256"),
        "dataset_kind": dataset_kind if dataset_kind in {"real", "toy", "unverified"} else "unverified",
        "embedding_kind": embedding_kind
        if embedding_kind in {"recorded", "live_api", "test_fixture", "unconfigured"}
        else "unverified",
        "warnings": [
            "数据和向量来源类型由输入报告声明；教学数据与测试向量不能用于宣称真实效果。",
            "仅对同一报告中同一批问题进行配对；来源组先组内平均，再对组等权重采样。",
            "未标注的检索结果在原评测中按零增益估计，不是确认负例；区间不能修复不完整标注带来的偏差。",
            "区间只反映观测组重采样的不确定性，不证明因果、跨领域泛化或实际系统整体质量。",
            "组数很少、组之间不独立、反复比较选最好结果时，区间可能不可靠；不要据此宣称效果提升。",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="对同一整库评测报告的两个方法做按来源组配对 bootstrap")
    parser.add_argument("report", help="现有 evaluation_report.json，不会被修改")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--metric", required=True, help="例如 ndcg@10、mrr@10、recall@10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--output", required=True, help="新 JSON 文件；拒绝覆盖已有文件")
    args = parser.parse_args()
    try:
        raw = Path(args.report).read_bytes()
        data = json.loads(raw)
        result = compare_methods(
            data, args.baseline, args.candidate, args.metric, seed=args.seed, samples=args.samples
        )
        result["evaluation_report_sha256"] = hashlib.sha256(raw).hexdigest()
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    except (ValueError, TypeError, OSError) as exc:
        parser.exit(2, f"配对比较失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
