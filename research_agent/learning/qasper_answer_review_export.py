"""Render an anonymous, editable human-review copy from frozen evaluation data."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import publish_new, read_json


def quote(text):
    return "\n".join("> " + line for line in str(text).splitlines()) or "> （空）"


def export(evaluation, retrieval, output):
    summary = read_json(evaluation / "summary.json")
    per_path = evaluation / "per-question.json"
    if digest(per_path.read_bytes()) != summary["per_question_sha256"]:
        raise ValueError("逐题评估文件指纹不匹配")
    retrieval_summary = read_json(retrieval / "summary.json")
    if (
        digest((retrieval / "summary.json").read_bytes()) != summary["retrieval_sha256"]
        or digest((retrieval / "prepared.json").read_bytes()) != retrieval_summary["prepared_sha256"]
    ):
        raise ValueError("盲审原文的检索快照不一致")
    prepared = {r["query_id"]: r for r in read_json(retrieval / "prepared.json")}
    rows = {r["query_id"]: r for r in read_json(per_path)}
    blind = read_json(evaluation / "human-review-blinded.json")
    mapping = read_json(evaluation / "human-review-map.json")
    arms = {(m["query_id"], m["label"]): m["arm"] for m in mapping}
    if len(rows) != summary["questions"] or len(blind) != len(rows) or len(arms) != 2 * len(rows):
        raise ValueError("盲审问题或映射不完整")
    lines = [
        "# 科研问答 A/B 人工复核稿",
        "",
        "此稿不显示方案名称或模型自评。请先根据问题、参考答案与论文片段独立填写，再查看方案映射。",
        "参考答案与证据标注可能不完整；若无法判断，请选择不确定，不要将未标注片段自动视为无关。",
        "答案正确性：正确／部分正确／错误／证据不足时合理说明／不确定。",
        "引文支持：支持／部分支持／不支持／无引用／不确定。请结合完整片段，而不只看引文是否逐字存在。",
        "",
    ]
    seen = set()
    for number, item in enumerate(blind, 1):
        qid = item["query_id"]
        if qid not in rows or qid not in prepared or qid in seen or len(item["alternatives"]) != 2:
            raise ValueError("盲审问题重复或缺失")
        seen.add(qid)
        row = rows[qid]
        if (
            item["paper_id"] != row["paper_id"]
            or item["question"] != row["question"]
            or item["reference_answers"] != row["reference_answers"]
            or {a["label"] for a in item["alternatives"]} != {"A", "B"}
            or {arms.get((qid, label)) for label in ("A", "B")} != {"independent", "fusion"}
        ):
            raise ValueError("盲审问题或参考答案与评估不一致")
        lines.extend([f"## {number}. 问题 `{qid}`", "", quote(item["question"]), "", "参考答案：", ""])
        for ref in item["reference_answers"]:
            lines.extend([quote(ref), ""])
        for alternative in item["alternatives"]:
            label = alternative["label"]
            arm = arms.get((qid, label))
            if (
                arm not in {"independent", "fusion"}
                or alternative["answer"] != row["arms"][arm]["answer"]
                or alternative["selected"] != prepared[qid]["arms"][arm]["selected"]
            ):
                raise ValueError("盲审回答与冻结结果不一致")
            answer = alternative["answer"]
            lines.extend([f"### 回答 {label}", "", quote(answer["answer"]), "", "给出的引用：", ""])
            if not answer["citations"]:
                lines.extend(["> 无引用", ""])
            for citation in answer["citations"]:
                lines.extend([f"- 片段 `{citation['chunk_id']}`", "", quote(citation["quote"]), ""])
            lines.extend(
                [
                    "- 答案正确性：________________",
                    "- 引文支持度：________________",
                    "- 备注：________________",
                    "",
                ]
            )
        left, right = item["alternatives"]
        if left["selected"] == right["selected"]:
            lines.extend(["### 两份回答所用的共同原文片段", ""])
            groups = [("", left["selected"])]
        else:
            groups = [(a["label"], a["selected"]) for a in item["alternatives"]]
        for label, chunks in groups:
            if label:
                lines.extend([f"### 回答 {label} 所用原文片段", ""])
            for c in chunks:
                lines.extend([f"**片段 `{c['id']}`**", "", quote(c["text"]), ""])
        lines.extend(["---", ""])
    output.mkdir(parents=True, exist_ok=False)
    path = output / "human-review-blinded.md"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    result = dict(
        questions=len(blind),
        output_sha256=digest(path.read_bytes()),
        source_blind_sha256=digest((evaluation / "human-review-blinded.json").read_bytes()),
        source_evaluation_sha256=digest((evaluation / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        status="blank_for_human_review_no_judgments_added",
    )
    publish_new(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="将冻结的 A/B 样本导出为人工复核稿")
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.evaluation, args.retrieval, args.output))


if __name__ == "__main__":
    main()
