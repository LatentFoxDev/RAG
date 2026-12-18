"""对已存科研原题输出计算全参考答案词元 F1，以及所供段落和页码的引用 F1。"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from pydantic import ValidationError

from research_agent.learning.qasper_answer_evaluate import answer_f1
from research_agent.learning.qasper_answer_live import answer_references
from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import _bind_claims
from scripts.prepare_local_vlm_data import jsonl


def retained(row, output):
    try:
        original = VisualAnswerOutput.model_validate_json(output["output"])
    except (ValidationError, TypeError):
        if output["scores"]["json_valid"]:
            raise ValueError("已登记为有效的模型答案无法复原") from None
        return "", set()
    claims, _, _, _ = _bind_claims(original, row["payload"]["sources"], list(row["images"].items()))
    verdicts = output.get("post_verdicts", {})
    kept = [c for i, c in enumerate(claims) if verdicts.get(str(i)) == "supported"]
    answer = " ".join(c["text"] for c in kept)
    if answer != output.get("post_answer", ""):
        raise ValueError("复核后可见的答案无法由冻结输出重建")
    if original.status == "insufficient" and not answer:
        answer = "Unanswerable"
    return answer, {sid for c in kept for sid in c["source_ids"]}


def score(rows, outputs, official):
    details = []
    seen = set()
    for row, output in zip(rows, outputs, strict=True):
        qid = row["provenance"]["question_id"]
        if (
            qid in seen
            or row["id"] != output["id"]
            or row["target"] != output["gold"]
            or row["payload"]["question"] != output["question"]
        ):
            raise ValueError("预测与已冻结的单个问题或标注不一致")
        seen.add(qid)
        question = next(q for q in official[row["paper_id"]]["qas"] if q["question_id"] == qid)
        if question["question"].strip() != row["provenance"]["raw_question"]:
            raise ValueError("与原始 QASPER 问句不符")
        references = answer_references(question)
        predicted, got = retained(row, output)
        expected = {r["source_id"] for c in row["target"]["claims"] for r in c["references"]}
        f1 = 2 * len(got & expected) / (len(got) + len(expected)) if got or expected else 1.0
        details.append(
            {
                "question_id": qid,
                "paper_id": row["paper_id"],
                "official_answers": len(references),
                "answer_f1": max((answer_f1(predicted, ref) for ref in references), default=0.0),
                "source_f1": f1,
                "source_exact": got == expected,
                "strict": output["scores"]["visible_grounded"],
            }
        )
    return {
        "questions": len(details),
        "papers": len({r["paper_id"] for r in details}),
        "mean_answer_token_f1": mean(r["answer_f1"] for r in details),
        "mean_supplied_source_f1": mean(r["source_f1"] for r in details),
        "exact_source_sets": sum(r["source_exact"] for r in details),
        "strict_hits": sum(r["strict"] for r in details),
        "details": details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "official", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = score(jsonl(args.data), jsonl(args.predictions), json.loads(args.official.read_bytes()))
    result["input_sha256"] = {
        n: hashlib.sha256(getattr(args, n).read_bytes()).hexdigest()
        for n in ("data", "predictions", "official")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "details"}))
