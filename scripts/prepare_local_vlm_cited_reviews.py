"""在同一真实回答、同论文撤证和固定模型输出上构建逐句复核对照。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from research_agent.evidence import normalize
from research_agent.retrieval import tokenize
from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import _bind_claims
from scripts.local_vlm_passages import intervals, review_reference_ids
from scripts.prepare_local_vlm_data import jsonl, make_review, stable_key
from scripts.train_local_vlm import grade_answer


def build_reviews(rows):
    pairs = {}
    for r in rows:
        key = r["paper_id"], r["provenance"]["question_id"]
        statuses = pairs.setdefault(key, {})
        status = r["target"]["status"]
        if status in statuses:
            raise ValueError("同一道题出现了重复标注")
        statuses[status] = r
    pool = sorted({pair["answerable"]["target"]["claims"][0]["text"] for pair in pairs.values()})
    for (paper, qid), pair in sorted(pairs.items()):
        pos, absent = pair["answerable"], pair["insufficient"]
        (claim,) = pos["target"]["claims"]
        (ref,) = claim["references"]
        answer = claim["text"]
        if re.search(r"\b(?:BIBREF|TABREF|FIGREF|CITE|FLOAT|FORMULA)\d*\b", answer, re.I):
            continue
        yield pos, claim, "supported", "human-supported", qid
        # A competing known answer occurring in the same cited sentence is a harder foil.
        original = normalize(ref["quote"]).casefold()
        alternatives = [
            text
            for text in pool
            if 3 < len(text) <= 68
            and text.casefold() in original
            and text.casefold() not in answer.casefold()
            and answer.casefold() not in text.casefold()
            and not set(tokenize(answer)) & set(tokenize(text))
        ]
        if alternatives and int(stable_key(qid)[0], 16) % 2:
            other = min(alternatives, key=lambda a: stable_key(qid + a))
            yield pos, {**claim, "text": other}, "insufficient", "same-sentence-alternative", qid
            continue
        terms = set(tokenize(pos["payload"]["question"]))
        candidates = [
            (s, s["text"][left:right])
            for s in absent["payload"]["sources"]
            for left, right in intervals(s["text"])
            if 12 <= right - left <= 480
            and answer.casefold() not in normalize(s["text"][left:right]).casefold()
        ]
        if not candidates:
            raise ValueError(f"{paper} 的撤证样本没有独立句子")
        s, quote = max(candidates, key=lambda x: (len(terms & set(tokenize(x[1]))), stable_key(qid + x[1])))
        wrong = {"text": answer, "references": [{"source_id": s["source_id"], "quote": quote}]}
        yield absent, wrong, "insufficient", "same-paper-withdrawn", qid


def fixed_reviews(rows, predictions):
    by_id = {r["id"]: r for r in predictions}
    if set(by_id) != {r["id"] for r in rows}:
        raise ValueError("冻结生成结果与待测的问题集合不一致")
    for row in rows:
        pred = by_id[row["id"]]
        if pred["gold"] != row["target"] or pred["question"] != row["payload"]["question"]:
            raise ValueError("冻结生成结果与来源不一致")
        try:
            result = VisualAnswerOutput.model_validate_json(pred["output"])
        except ValueError:
            continue
        if result.status != "answerable":
            continue
        for i, raw in enumerate(result.claims):
            single = VisualAnswerOutput(status="answerable", claims=[raw])
            accepted, _, _, _ = _bind_claims(single, row["payload"]["sources"], list(row["images"].items()))
            if not accepted:
                continue
            _, _, answer, cited = grade_answer(accepted, row["target"]["claims"])
            precise = all(
                any(
                    wanted["source_id"] == ref.source_id
                    and (
                        normalize(wanted["quote"]) in normalize(ref.quote)
                        or normalize(ref.quote) in normalize(wanted["quote"])
                    )
                    for c in row["target"]["claims"]
                    for wanted in c["references"]
                )
                for ref in raw.references
            )
            status = (
                "supported"
                if row["target"]["status"] == "answerable" and answer and cited and precise
                else "insufficient"
            )
            yield row, raw.model_dump(), status, "frozen-generated", f"{row['id']}:{i}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for p in args.input for r in jsonl(p)]
    if any(r["images"] for r in rows):
        raise ValueError("该逐句复核实验只接受存档正文")
    cases = fixed_reviews(rows, jsonl(args.predictions)) if args.predictions else build_reviews(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    papers = set()
    with (
        (args.out / "whole.jsonl").open("x", encoding="utf-8", newline="\n") as whole,
        (args.out / "cited.jsonl").open("x", encoding="utf-8", newline="\n") as cited,
    ):
        for row, claim, status, kind, key in cases:
            source_ids = {ref["source_id"] for ref in claim["references"]}
            review = make_review(row, [claim], source_ids, status, "cited-review-" + kind)
            review["id"] = f"review-v23:{key}:{kind}"
            review["provenance"] = {
                "question_id": row["provenance"]["question_id"],
                "parent_id": row["id"],
                "candidate_references": claim["references"],
                "label_source": "automatic strict answer, source and quoted passage comparison"
                if args.predictions
                else "QASPER extractive annotation and matched counterexample",
            }
            refs = review_reference_ids(review["payload"], review["images"], [claim])
            whole.write(json.dumps(review, ensure_ascii=False, separators=(",", ":")) + "\n")
            review["payload"]["cited_review"] = refs
            cited.write(json.dumps(review, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[kind + "/" + status] += 1
            papers.add(row["paper_id"])
    info = {
        "counts": counts,
        "papers": len(papers),
        "inputs_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.input],
        "input_predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest()
        if args.predictions
        else None,
        "corpus_sha256": {
            p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.out.glob("*.jsonl"))
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
