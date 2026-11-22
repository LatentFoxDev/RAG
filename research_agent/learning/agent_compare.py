"""Compare human-judged, paired Agent runs without treating unknowns as failures.

The input is an explicit, user-prepared JSON record; this module does not run an
Agent, call a model, verify the annotators, or generate ground-truth labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON 包含重复字段")
        result[key] = value
    return result


def _bad_constant(_):
    raise ValueError("JSON 不能包含非有限数值")


def _text(value, field, limit=500):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or value != value.strip():
        raise ValueError(f"{field} 必须为非空文本且不能带首尾空白")
    return value


def _exact(obj, keys, field, *, optional=()):
    if not isinstance(obj, dict) or not set(keys) <= set(obj) or set(obj) - set(keys) - set(optional):
        raise ValueError(f"{field} 字段不完整或包含未知字段")


def _conditions(value):
    _exact(value, ("corpus_sha256", "model", "retrieval", "max_model_calls", "base_prompt_id"), "conditions")
    digest = value["corpus_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("corpus_sha256 必须为 64 位小写 SHA-256")
    _text(value["base_prompt_id"], "base_prompt_id")
    if type(value["max_model_calls"]) is not int or not 1 <= value["max_model_calls"] <= 100:
        raise ValueError("max_model_calls 必须为 1 至 100 的整数")
    model = value["model"]
    _exact(model, ("provider", "name", "temperature", "max_output_tokens"), "model")
    _text(model["provider"], "model.provider")
    _text(model["name"], "model.name")
    temperature = model["temperature"]
    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature 必须为 null 或 0 至 2 的有限数值")
    if type(model["max_output_tokens"]) is not int or not 1 <= model["max_output_tokens"] <= 1_000_000:
        raise ValueError("max_output_tokens 无效")
    retrieval = value["retrieval"]
    _exact(
        retrieval,
        ("mode", "embedding_model", "candidate_limit", "rrf_k", "rerank_model", "allow_web"),
        "retrieval",
    )
    if retrieval["mode"] not in ("bm25", "vector", "rrf"):
        raise ValueError("检索模式必须为 bm25、vector 或 rrf")
    for key in ("embedding_model", "rerank_model"):
        if (
            not isinstance(retrieval[key], str)
            or len(retrieval[key]) > 500
            or retrieval[key] != retrieval[key].strip()
        ):
            raise ValueError(f"retrieval.{key} 必须为文本")
    if retrieval["mode"] in ("vector", "rrf") and not retrieval["embedding_model"]:
        raise ValueError("向量检索必须指明 embedding_model")
    for key, maximum in (("candidate_limit", 100), ("rrf_k", 1000)):
        if type(retrieval[key]) is not int or not 1 <= retrieval[key] <= maximum:
            raise ValueError(f"retrieval.{key} 超出范围")
    if type(retrieval["allow_web"]) is not bool:
        raise ValueError("retrieval.allow_web 必须为布尔值")
    if retrieval["allow_web"]:
        raise ValueError("当前比较仅支持关闭联网的固定语料；联网来源需先固定快照")
    return value


def compare_agents(data):
    _exact(data, ("schema_version", "dataset_kind", "questions", "runs"), "实验")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("不支持此实验格式版本")
    if data["dataset_kind"] not in ("real", "toy", "unverified"):
        raise ValueError("dataset_kind 必须为 real、toy 或 unverified")
    questions = data["questions"]
    if not isinstance(questions, list) or not 1 <= len(questions) <= 10000:
        raise ValueError("questions 必须包含 1 至 10000 个问题")
    catalog = {}
    for question in questions:
        _exact(question, ("query_id", "question", "facts"), "问题")
        qid = _text(question["query_id"], "query_id", 200)
        text = _text(question["question"], "question", 6000)
        facts = question["facts"]
        if qid in catalog or not isinstance(facts, list) or not 1 <= len(facts) <= 100:
            raise ValueError("问题 ID 重复或事实列表为空/过大")
        fact_ids = set()
        for fact in facts:
            _exact(fact, ("fact_id", "description"), "事实")
            fid = _text(fact["fact_id"], "fact_id", 200)
            _text(fact["description"], "fact.description", 2000)
            if fid in fact_ids:
                raise ValueError("问题中的事实 ID 重复")
            fact_ids.add(fid)
        catalog[qid] = (text, fact_ids)
    runs = data["runs"]
    if not isinstance(runs, list) or not 2 <= len(runs) <= 100000:
        raise ValueError("runs 数量无效")
    indexed, conditions, strategies, strategy_limits = {}, None, set(), {}
    for run in runs:
        _exact(
            run,
            (
                "query_id",
                "question",
                "strategy",
                "conditions",
                "run_status",
                "actual_model_calls",
                "reported_tokens",
                "judgments",
            ),
            "运行记录",
            optional=("max_followups",),
        )
        qid = _text(run["query_id"], "run.query_id", 200)
        if qid not in catalog or run["question"] != catalog[qid][0]:
            raise ValueError("运行问题与问题清单不一致")
        strategy = _text(run["strategy"], "strategy", 200)
        max_followups = run.get("max_followups")
        if max_followups is not None and (type(max_followups) is not int or not 0 <= max_followups <= 3):
            raise ValueError("max_followups 必须为 null 或 0 至 3 的整数")
        if strategy in strategy_limits and strategy_limits[strategy] != max_followups:
            raise ValueError("同一策略的补检上限必须一致，已知和未知不能混用")
        strategy_limits[strategy] = max_followups
        key = (qid, strategy)
        if key in indexed:
            raise ValueError("同一问题和策略只能有一条运行记录")
        current = _conditions(run["conditions"])
        if conditions is None:
            conditions = current
        elif current != conditions:
            raise ValueError("语料、模型、检索配置、提示模板或预算不一致，不能配对")
        if run["run_status"] != "completed":
            raise ValueError("只比较已完成的运行；未完成记录须单独分析")
        calls, tokens = run["actual_model_calls"], run["reported_tokens"]
        if type(calls) is not int or not 0 <= calls <= conditions["max_model_calls"]:
            raise ValueError("实际模型调用次数无效或超过预算")
        if tokens is not None and (type(tokens) is not int or not 0 <= tokens <= 1_000_000_000):
            raise ValueError("reported_tokens 必须是非负整数或 null")
        judgments = run["judgments"]
        if not isinstance(judgments, list):
            raise ValueError("judgments 必须为列表")
        assessments = {}
        for judgment in judgments:
            _exact(judgment, ("fact_id", "status", "judge_type", "annotator"), "人工判断")
            fid = _text(judgment["fact_id"], "judgment.fact_id", 200)
            status = judgment["status"]
            if fid not in catalog[qid][1] or fid in assessments:
                raise ValueError("事实判断重复或不存在")
            if status not in ("covered", "not_covered", "unknown"):
                raise ValueError("事实判断状态无效")
            if status != "unknown":
                if judgment["judge_type"] != "human":
                    raise ValueError("已判事实必须由人工判断，不能使用模型自评")
                _text(judgment["annotator"], "annotator", 200)
            elif judgment["judge_type"] != "unknown" or judgment["annotator"] != "":
                raise ValueError("未知判断的 judge_type 必须为 unknown，annotator 为空")
            assessments[fid] = status
        indexed[key] = {"calls": calls, "tokens": tokens, "judgments": assessments}
        strategies.add(strategy)
        if len(strategies) > 8:
            raise ValueError("策略数量不能超过 8 个")
    if len(strategies) < 2 or set(indexed) != {(qid, strategy) for qid in catalog for strategy in strategies}:
        raise ValueError("每个问题必须具备每种策略各一条已完成运行")

    summary, per_query = {}, []
    for qid in sorted(catalog):
        statuses = {}
        for strategy in sorted(strategies):
            item = indexed[(qid, strategy)]
            labels = {fid: item["judgments"].get(fid, "unknown") for fid in sorted(catalog[qid][1])}
            covered = sum(v == "covered" for v in labels.values())
            missing = sum(v == "unknown" for v in labels.values())
            judged = len(labels) - missing
            statuses[strategy] = {
                "max_followups": strategy_limits[strategy],
                "actual_model_calls": item["calls"],
                "reported_tokens": item["tokens"],
                "covered": covered,
                "judged": judged,
                "unknown": missing,
                "coverage_among_judged": covered / judged if judged else None,
                "facts": labels,
            }
        per_query.append({"query_id": qid, "question": catalog[qid][0], "strategies": statuses})
    for strategy in sorted(strategies):
        rows = [row["strategies"][strategy] for row in per_query]
        valid = [row["coverage_among_judged"] for row in rows if row["coverage_among_judged"] is not None]
        measured = [row["reported_tokens"] for row in rows if row["reported_tokens"] is not None]
        summary[strategy] = {
            "max_followups": strategy_limits[strategy],
            "questions": len(rows),
            "mean_actual_model_calls": sum(row["actual_model_calls"] for row in rows) / len(rows),
            "reported_tokens_known_runs": len(measured),
            "reported_tokens_unknown_runs": len(rows) - len(measured),
            "mean_reported_tokens_known_only": sum(measured) / len(measured) if measured else None,
            "covered_facts": sum(row["covered"] for row in rows),
            "judged_facts": sum(row["judged"] for row in rows),
            "unknown_facts": sum(row["unknown"] for row in rows),
            "questions_with_judgments": len(valid),
            "mean_coverage_among_judged_questions": sum(valid) / len(valid) if valid else None,
        }
    paired = []
    ordered = sorted(strategies)
    for i, baseline in enumerate(ordered):
        for candidate in ordered[i + 1 :]:
            comparable = left = right = questions_with_overlap = 0
            for row in per_query:
                a, b = row["strategies"][baseline]["facts"], row["strategies"][candidate]["facts"]
                ids = [fid for fid in a if a[fid] != "unknown" and b[fid] != "unknown"]
                questions_with_overlap += bool(ids)
                comparable += len(ids)
                left += sum(a[fid] == "covered" for fid in ids)
                right += sum(b[fid] == "covered" for fid in ids)
            paired.append(
                {
                    "baseline": baseline,
                    "candidate": candidate,
                    "baseline_max_followups": strategy_limits[baseline],
                    "candidate_max_followups": strategy_limits[candidate],
                    "followup_limit_relation": (
                        "unknown"
                        if strategy_limits[baseline] is None or strategy_limits[candidate] is None
                        else "same"
                        if strategy_limits[baseline] == strategy_limits[candidate]
                        else "different"
                    ),
                    "commonly_judged_facts": comparable,
                    "questions_with_common_judgments": questions_with_overlap,
                    "baseline_coverage": left / comparable if comparable else None,
                    "candidate_coverage": right / comparable if comparable else None,
                    "difference_candidate_minus_baseline": (right - left) / comparable
                    if comparable
                    else None,
                }
            )
    return {
        "schema_version": 1,
        "kind": "paired_human_agent_coverage",
        "dataset_kind": data["dataset_kind"],
        "conditions": conditions,
        "strategy_max_followups": {name: strategy_limits[name] for name in sorted(strategies)},
        "summary": summary,
        "per_query": per_query,
        "paired": paired,
        "warnings": [
            "事实覆盖是输入中声明的人工判断，不核验标注者身份或标注正确性。",
            "未知及缺失判断不等于未覆盖；策略间覆盖只在双方均已判的事实对上按事实数加权比较。",
            "预算上限不代表实际调用次数；token 仅统计服务报告的已知值，未知值不按零计。",
            "一致性仅涵盖输入中显式记录的条件；无法证明语料、模型远程权重及其他未记录条件不变。",
            "补检上限是策略的显式实验变量；缺失为未知，不猜测默认值。上限不同时不能把差异仅归因于策略。",
            "未提供价格与延迟，因此不估算费用或响应速度；样例与小样本不能证明泛化或因果效果。",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="比较人工判定的配对 Agent 策略运行；不调用模型")
    parser.add_argument("input", help="用户提供的显式实验记录 JSON")
    parser.add_argument("--output", required=True, help="不存在的新结果文件")
    args = parser.parse_args()
    try:
        with Path(args.input).open("rb") as source:
            raw = source.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024:
            raise ValueError("输入超过 64 MiB")
        data = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_bad_constant)
        result = compare_agents(data)
        result["input_sha256"] = hashlib.sha256(raw).hexdigest()
        with Path(args.output).open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    except (ValueError, OSError, TypeError) as exc:
        parser.exit(2, f"Agent 对照失败：{exc}\n")
    print(
        json.dumps(
            {"strategies": list(result["summary"]), "questions": len(result["per_query"])}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
