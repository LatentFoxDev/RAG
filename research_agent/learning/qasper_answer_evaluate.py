"""Paired, answer-grounded evaluation; model judgments remain model judgments."""

from __future__ import annotations

import argparse
import json
import random
import re
import string
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_answer_live import answer_references, validate_answer, validate_judgment
from research_agent.learning.qasper_diagnose import coverage, digest, paper_chunks, reference_sets
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, publish_new, read_json


def answer_f1(prediction, reference):
    def tokens(text):
        text = "".join(c for c in text.lower() if c not in string.punctuation)
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    p, r = tokens(prediction), tokens(reference)
    overlap = sum((Counter(p) & Counter(r)).values())
    return 2 * overlap / (len(p) + len(r)) if overlap and p and r else 0.0


def paired_interval(values, seed=42, samples=2000):
    if not values:
        raise ValueError("配对样本为空")
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(samples))
    return dict(
        mean=sum(values) / len(values),
        percentile_95_interval=[estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]],
        unit="one_question_per_paper",
        seed=seed,
        samples=samples,
    )


def verified_phase(path, phase, sample_sha, retrieval_sha):
    config, summary = read_json(path / "protocol.json"), read_json(path / "summary.json")
    if (
        summary["phase"] != phase
        or summary["status"] != "complete"
        or summary["protocol_sha256"] != fingerprint(config)
        or config["sample_sha256"] != sample_sha
        or config["retrieval_sha256"] != retrieval_sha
    ):
        raise ValueError("真实模型阶段身份或状态不一致")
    return config, summary


def evaluate(dataset_dir, sample_dir, retrieval, answers, judges, output):
    sample = read_json(sample_dir / "sample.json")
    sample_sha = digest((sample_dir / "sample.json").read_bytes())
    rconf, rsum = read_json(retrieval / "protocol.json"), read_json(retrieval / "summary.json")
    if (
        rsum["protocol_sha256"] != fingerprint(rconf)
        or rconf["sample_sha256"] != sample_sha
        or rsum["prepared_sha256"] != digest((retrieval / "prepared.json").read_bytes())
    ):
        raise ValueError("检索协议不匹配")
    retrieval_sha = digest((retrieval / "summary.json").read_bytes())
    _, asum = verified_phase(answers, "answer", sample_sha, retrieval_sha)
    jconf, jsum = verified_phase(judges, "judge", sample_sha, retrieval_sha)
    if jconf["answer_summary_sha256"] != digest((answers / "summary.json").read_bytes()):
        raise ValueError("评审与回答快照不匹配")
    source_bytes = (dataset_dir / f"qasper-{sample['split']}-v0.3.json").read_bytes()
    if digest(source_bytes) != sample["dataset_sha256"]:
        raise ValueError("数据源不匹配")
    source = json.loads(source_bytes)
    prepared = read_json(retrieval / "prepared.json")
    if len(prepared) != sample["count"] or {(r["paper_id"], r["query_id"]) for r in prepared} != {
        (x["paper_id"], x["query_id"]) for x in sample["papers"]
    }:
        raise ValueError("问题集合不完整")
    rows, blinded, blind_map = [], [], []
    for row in prepared:
        qid, pid = row["query_id"], row["paper_id"]
        paper = source[pid]
        qa = next(q for q in paper["qas"] if q["question_id"] == qid)
        if row["question"] != qa["question"]:
            raise ValueError("问题原文不匹配")
        chunks, paragraphs = paper_chunks(pid, paper, 900, 120)
        original = {c["id"]: c for c in chunks}
        refs, _, disagree = reference_sets(qa, paragraphs)
        hrefs, _ = highlight_references(qa, refs, paragraphs)
        gold_answers = answer_references(qa)
        if disagree or not refs or not hrefs or not gold_answers:
            raise ValueError("采样问题不再符合条件")
        per_arm, blind_arms = {}, []
        for arm in ("independent", "fusion"):
            name = digest(f"{qid}:{arm}".encode()) + ".json"
            apath, jpath = answers / "results" / name, judges / "results" / name
            if asum["result_file_sha256"].get(name) != digest(apath.read_bytes()) or jsum[
                "result_file_sha256"
            ].get(name) != digest(jpath.read_bytes()):
                raise ValueError("模型响应与汇总指纹不一致")
            a, j = read_json(apath), read_json(jpath)
            if a["status"] != "ok" or j["status"] != "ok" or a["query_id"] != qid or j["query_id"] != qid:
                raise ValueError("回答或评审未成功")
            selected = row["arms"][arm]["selected"]
            for c in selected:
                if c["id"] not in original or any(original[c["id"]][k] != c[k] for k in c):
                    raise ValueError("提供给模型的片段与原文不一致")
            parsed = validate_answer(a["value"], selected)
            judgment = validate_judgment(j["value"])
            if parsed != a["parsed"] or judgment != j["parsed"]:
                raise ValueError("回答或模型评审解析不一致")
            f1 = max(answer_f1(parsed["answer"], ref) for ref in gold_answers)
            per_arm[arm] = dict(
                answer=parsed,
                model_judgment=judgment,
                lexical_answer_f1=f1,
                paragraph_evidence=coverage(refs, selected, paragraphs),
                highlight_evidence=highlight_coverage(hrefs, selected, paragraphs),
                context_units=row["arms"][arm]["context_units"],
            )
            blind_arms.append(dict(arm=arm, answer=parsed, selected=selected))
        # Human review file deliberately omits system labels and model judgments.
        if int(digest((qid + ":blind").encode())[-1], 16) % 2:
            blind_arms.reverse()
        blind_rows = []
        for i, item in enumerate(blind_arms):
            label = "A" if i == 0 else "B"
            blind_rows.append(
                dict(
                    label=label,
                    answer=item["answer"],
                    selected=item["selected"],
                    human_answer_correctness=None,
                    human_citation_support=None,
                    human_notes="",
                )
            )
            blind_map.append(dict(query_id=qid, label=label, arm=item["arm"]))
        blinded.append(
            dict(
                query_id=qid,
                paper_id=pid,
                question=qa["question"],
                reference_answers=gold_answers,
                alternatives=blind_rows,
                human_review_status="pending",
            )
        )
        rows.append(
            dict(
                query_id=qid,
                paper_id=pid,
                question=qa["question"],
                reference_answers=gold_answers,
                arms=per_arm,
                human_review_status="pending",
            )
        )
    totals = {}
    for arm in ("independent", "fusion"):
        items = [r["arms"][arm] for r in rows]
        totals[arm] = dict(
            questions=len(items),
            model_judged_correct=sum(i["model_judgment"]["answer_correctness"] == "correct" for i in items),
            model_judged_supported=sum(i["model_judgment"]["citation_support"] == "supported" for i in items),
            answers_with_all_exact_citations=sum(i["answer"]["all_citations_valid"] for i in items),
            answers_without_citations=sum(not i["answer"]["citations"] for i in items),
            flagged_insufficient=sum(i["answer"]["insufficient_evidence"] for i in items),
            complete_highlight_sets=sum(i["highlight_evidence"]["complete_any"] for i in items),
            mean_lexical_answer_f1=sum(i["lexical_answer_f1"] for i in items) / len(items),
        )
    f1_delta = [
        r["arms"]["fusion"]["lexical_answer_f1"] - r["arms"]["independent"]["lexical_answer_f1"] for r in rows
    ]
    correct_delta = [
        int(r["arms"]["fusion"]["model_judgment"]["answer_correctness"] == "correct")
        - int(r["arms"]["independent"]["model_judgment"]["answer_correctness"] == "correct")
        for r in rows
    ]
    output.mkdir(parents=True, exist_ok=False)
    publish_new(output / "per-question.json", rows)
    publish_new(output / "human-review-blinded.json", blinded)
    publish_new(output / "human-review-map.json", blind_map)
    result = dict(
        questions=len(rows),
        arms=totals,
        lexical_f1_paired=paired_interval(f1_delta),
        model_judged_correct_paired=paired_interval(correct_delta),
        answer_usage=asum["usage_reported"],
        judge_usage=jsum["usage_reported"],
        answer_calls=asum["calls"],
        judge_calls=jsum["calls"],
        missing_usage=asum["missing_usage"] + jsum["missing_usage"],
        sample_sha256=sample_sha,
        retrieval_sha256=retrieval_sha,
        per_question_sha256=digest((output / "per-question.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "仅 30 道每篇一题的可映射文本问题；不代表全测试集、图表或无答案情形。",
            "评审与回答使用同一供应商模型，判定可能有自评偏差，不是人工或独立金标准。",
            "英文词面 F1 只是参考指标，不等于事实正确或语义一致。",
            "引用原文精确匹配只证明可定位，不保证支持回答。",
            "验证集已被用于提出方案；本子集排除了已知 20 篇历史测试论文但模型预训练语料未知。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="已冻结的真实问答配对评估与盲审材料")
    for name in ("dataset-dir", "sample-dir", "retrieval", "answers", "judges", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        args.dataset_dir, args.sample_dir, args.retrieval, args.answers, args.judges, args.output
    )
    print(
        {
            k: result[k]
            for k in (
                "questions",
                "arms",
                "lexical_f1_paired",
                "model_judged_correct_paired",
                "answer_usage",
                "judge_usage",
            )
        }
    )


if __name__ == "__main__":
    main()
