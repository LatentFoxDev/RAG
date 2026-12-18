"""对已存的真实检索快照和冻结的模型输出，核对完整参考答案和原始标注页。"""

import argparse
import json
from pathlib import Path
from statistics import mean

from research_agent.learning.qasper_answer_evaluate import answer_f1
from research_agent.learning.qasper_answer_live import answer_references
from scripts.evaluate_local_vlm_candidate import fingerprint
from scripts.prepare_local_vlm_data import jsonl
from scripts.train_local_vlm import matches


def score(inputs, labels, outputs, official):
    results = []
    seen = set()
    for row, label, prediction in zip(inputs, labels, outputs, strict=True):
        for field in ("id", "paper_id", "snapshot_id"):
            if row[field] != label[field] or row[field] != prediction[field]:
                raise ValueError(f"预测快照与评测标注不一致 {field}")
        question_id = label["question_id"]
        if question_id in seen:
            raise ValueError("题号重复")
        seen.add(question_id)
        question = next(q for q in official[row["paper_id"]]["qas"] if q["question_id"] == question_id)
        query = row["payload"]["question"]
        if query != prediction["question"] or query != question["question"].strip():
            raise ValueError("与原始研究者问句不一致")
        references = answer_references(question)
        sources = {s["source_id"]: s for s in row["payload"]["sources"]}
        if not references or any(s["pdf_sha256"] != label["gold_paper_sha256"] for s in sources.values()):
            raise ValueError("参考答案缺失或所引档案与原始文档不符")
        claims = prediction["post_claims"]
        text = " ".join(c["text"] for c in claims)
        if not text and prediction["parsed_status"] == "insufficient":
            text = "Unanswerable"
        cited = sorted({sources[sid]["page_number"] for c in claims for sid in c["source_ids"]})
        page = label["gold_figure_page"]
        correct = bool(claims) and matches(text, label["reference_answer"])
        results.append(
            {
                "question_id": question_id,
                "paper_id": row["paper_id"],
                "question": query,
                "answer": text,
                "reference_answer": label["reference_answer"],
                "answer_token_f1": max(answer_f1(text, ref) for ref in references),
                "answer_match": correct,
                "gold_page": page,
                "cited_pages": cited,
                "gold_page_retrieved": page in label["after"],
                "gold_page_cited": page in cited,
                "answer_and_gold_page": correct and page in cited,
                "requires_author_paragraphs": label["required_author_paragraphs"],
            }
        )
    return {
        "questions": len(results),
        "papers": len({r["paper_id"] for r in results}),
        "mean_answer_token_f1": mean(r["answer_token_f1"] for r in results),
        **{
            key: sum(r[key] for r in results)
            for key in ("answer_match", "gold_page_retrieved", "gold_page_cited", "answer_and_gold_page")
        },
        "details": results,
    }


def main(args):
    predictions = args.run / "eval/predictions.jsonl"
    receipt = json.loads((args.run / "receipt.json").read_bytes())
    if (
        fingerprint(args.data) != receipt["data_sha256"]
        or fingerprint(predictions) != receipt["predictions_sha256"]
    ):
        raise ValueError("冻结输入或模型输出的文件校验失败")
    result = score(
        jsonl(args.data), jsonl(args.gold), jsonl(predictions), json.loads(args.official.read_bytes())
    )
    result["sha256"] = {
        name: fingerprint(file)
        for name, file in (
            ("packets", args.data),
            ("gold", args.gold),
            ("predictions", predictions),
            ("official", args.official),
        )
    }
    output = args.run / "scored.json"
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "details"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "gold", "run", "official"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
