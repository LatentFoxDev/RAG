"""Create a reviewable report of all differing, frozen candidate pools."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_agent.learning.qasper_answer_review_export import quote
from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_rerank import publish_new, read_json

CATEGORY = {
    "covers_full_marked_highlight": "覆盖一条已映射高亮",
    "overlaps_marked_highlight_partially": "部分重叠已映射高亮",
    "marked_paragraph_without_highlight_overlap": "来自标注段落，但不重叠高亮",
    "no_mapped_highlight_overlap_unjudged": "未与已映射高亮重叠，相关性待核实",
}


def export(analysis, retrieval, output):
    report = read_json(analysis / "summary.json")
    retrieval_report = read_json(retrieval / "summary.json")
    if (
        digest((analysis / "per-question.json").read_bytes()) != report["per_question_sha256"]
        or digest((retrieval / "summary.json").read_bytes()) != report["retrieval_summary_sha256"]
        or digest((retrieval / "prepared.json").read_bytes()) != retrieval_report["prepared_sha256"]
    ):
        raise ValueError("差异分析或检索数据身份不匹配")
    rows = read_json(analysis / "per-question.json")
    prepared = {r["query_id"]: r for r in read_json(retrieval / "prepared.json")}
    if len(rows) != report["questions"] or len(prepared) != len(rows):
        raise ValueError("问题集合不完整")
    lines = [
        "# 检索候选差异复核稿",
        "",
        "本稿是对已使用过的 30 道测试样本的事后分析，不应用这些样本继续选参。",
        "列出 16 道候选集合不同的问题及两侧全部独有片段；未与人工高亮重叠不等于无关。",
        "重排名次是各自候选池内的名次；得分是 CrossEncoder 原始分数，不是概率。",
        "参考答案可能不一致，标注也可能遗漏有效证据；判断支持关系时请阅读完整上下文。",
        "",
    ]
    exported, total = 0, 0
    for row in rows:
        if not any(row["only_counts"].values()):
            continue
        qid = row["query_id"]
        source = prepared.get(qid)
        if source is None or source["paper_id"] != row["paper_id"] or source["question"] != row["question"]:
            raise ValueError("问题与已冻结上下文不一致")
        exported += 1
        lines.extend(
            [
                f"## {exported}. 论文 `{row['paper_id']}`",
                "",
                "问题：",
                "",
                quote(row["question"]),
                "",
                "参考答案：",
                "",
            ]
        )
        for answer in row["reference_answers"]:
            lines.extend([quote(answer), ""])
        lines.extend(
            [
                f"两组共同候选：{row['shared_count']} 条；独立编码独有：{row['only_counts']['independent']} 条；融合独有：{row['only_counts']['fusion']} 条。",
                "",
                "已映射高亮线索：",
                "",
            ]
        )
        for ref in row["annotated_highlights"]:
            lines.extend([f"- 标注 {ref['annotation_index']}（一套可替代参考）", ""])
            for target in ref["targets"]:
                lines.extend([quote(target["text"]), ""])
        for arm, label in (("independent", "独立编码"), ("fusion", "向量融合")):
            candidates = row["exclusive_candidates"][arm]
            if {c["chunk_id"] for c in candidates} != (
                set(source["arms"][arm]["candidate_ids"])
                - set(source["arms"]["fusion" if arm == "independent" else "independent"]["candidate_ids"])
            ):
                raise ValueError("独有候选与冻结集合不一致")
            lines.extend([f"### {label}独有候选", ""])
            for c in candidates:
                total += 1
                category = CATEGORY[c["annotation_overlap"]["category"]]
                lines.extend(
                    [
                        f"**`{c['chunk_id']}`**｜召回第 {c['retrieval_rank']}｜重排第 {c['rerank_rank']}｜分数 {c['rerank_score']:.4f}",
                        "",
                        f"章节：{c['section'] or '未提供'}；标注位置：{category}",
                        "",
                        quote(c["text"]),
                        "",
                        "- 与问题关系：________________",
                        "- 是否补充最终回答缺失的信息：________________",
                        "- 备注：________________",
                        "",
                    ]
                )
        left, right = source["arms"]["independent"]["selected"], source["arms"]["fusion"]["selected"]
        if left != right:
            raise ValueError("原实验最终上下文并不一致")
        lines.extend(["### 两组最终共同使用的原文片段", ""])
        for chunk in left:
            lines.extend([f"**`{chunk['id']}`**", "", quote(chunk["text"]), ""])
        lines.extend(["---", ""])
    if exported != report["differing_candidate_questions"] or total != sum(
        report["exclusive_candidates"].values()
    ):
        raise ValueError("导出问题或候选数量不完整")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "candidate-review.md"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    result = dict(
        status="blank_for_human_review_no_judgments_added",
        questions=exported,
        candidates=total,
        output_sha256=digest(path.read_bytes()),
        source_sha256=report["per_question_sha256"],
        implementation_sha256=digest(Path(__file__).read_bytes()),
    )
    publish_new(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="导出候选差异的人工复核稿")
    for name in ("analysis", "retrieval", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.analysis, args.retrieval, args.output))


if __name__ == "__main__":
    main()
