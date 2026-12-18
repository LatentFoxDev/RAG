"""核对同一问题在原文存在与撤去时的行为，复查逐字引文。"""

import argparse
import json
import math
from pathlib import Path

from pydantic import ValidationError

from research_agent.evidence import normalize
from research_agent.schemas import VisualAnswerOutput
from scripts.prepare_local_vlm_data import jsonl, validate_answer


def overlaps_annotation(predicted, original):
    a, b = normalize(predicted), normalize(original)
    return bool(a and b and min(len(a), len(b)) >= min(24, len(b)) and (a in b or b in a))


def cited_passage(pred, row):
    try:
        answer = VisualAnswerOutput.model_validate_json(pred["output"])
    except (ValueError, ValidationError):
        return False
    if answer.status != "answerable" or not validate_answer(
        answer.model_dump(), row["payload"]["sources"], []
    ):
        return False
    expected = [r for claim in row["target"]["claims"] for r in claim["references"]]
    predicted = [r for claim in answer.claims for r in claim.references]
    return (
        bool(expected and predicted)
        and all(
            any(
                r.source_id == ref["source_id"] and overlaps_annotation(r.quote, ref["quote"])
                for ref in expected
            )
            for r in predicted
        )
        and all(
            any(
                r.source_id == ref["source_id"] and overlaps_annotation(r.quote, ref["quote"])
                for r in predicted
            )
            for ref in expected
        )
    )


def summarize(rows, predictions):
    by_id = {r["id"]: r for r in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("预测与整套配对题不一致")
    by_question = {}
    for row in rows:
        pred = by_id[row["id"]]
        if (
            pred["paper_id"] != row["paper_id"]
            or pred["gold"] != row["target"]
            or pred["question"] != row["payload"]["question"]
        ):
            raise ValueError("样本身份或标注不一致")
        key = row["paper_id"], row["provenance"]["question_id"]
        pair = by_question.setdefault(key, {})
        scores = pred["scores"]
        if row["target"]["status"] == "answerable":
            pair["visible_answer_and_source"] = bool(scores["visible_grounded"])
            pair["exact_passage"] = cited_passage(pred, row)
            pair["supported_answer_and_passage"] = pair["visible_answer_and_source"] and pair["exact_passage"]
        else:
            pair["direct_refusal"] = bool(scores.get("safe_refusal"))
            pair["no_visible_error"] = bool(scores["visible_grounded"])
            pair["visible_error"] = bool(scores.get("visible_claims"))
    keys = {
        "visible_answer_and_source",
        "exact_passage",
        "supported_answer_and_passage",
        "direct_refusal",
        "no_visible_error",
        "visible_error",
    }
    if not by_question or any(set(pair) != keys for pair in by_question.values()):
        raise ValueError("存在缺少正例或撤证据样本的题对")
    for pair in by_question.values():
        pair["both_behaviors"] = pair["supported_answer_and_passage"] and pair["no_visible_error"]
    measures = sorted(next(iter(by_question.values())))
    count = len(by_question)
    return {
        "papers": count,
        "counts": {k: sum(pair[k] for pair in by_question.values()) for k in measures},
        "by_paper_question": {f"{p}/{q}": pair for (p, q), pair in sorted(by_question.items())},
    }


def compare(left, right):
    a, b = left["by_paper_question"], right["by_paper_question"]
    if set(a) != set(b):
        raise ValueError("比较条件没有使用相同题对")
    comparison = {}
    for measure in left["counts"]:
        gains = sum(b[k][measure] and not a[k][measure] for k in a)
        losses = sum(a[k][measure] and not b[k][measure] for k in a)
        n = gains + losses
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
        comparison[measure] = {
            "false_to_true": gains,
            "true_to_false": losses,
            "tied": len(a) - n,
            "paired_sign_p": round(p, 6),
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = jsonl(args.data)
    names = (args.base, args.candidate)
    a, b = [summarize(rows, jsonl(path / "predictions.jsonl")) for path in names]
    data = {"base": a, "candidate": b, "paired": compare(a, b)}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    print(json.dumps({path.name: value["counts"] for path, value in zip(names, (a, b), strict=True)}))


if __name__ == "__main__":
    main()
