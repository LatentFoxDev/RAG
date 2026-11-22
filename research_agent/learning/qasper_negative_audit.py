"""Audit weak training negatives for answer-string overlap, without asserting false labels."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .qasper_hybrid_ce_study import sha256_file
from .qasper_negative_mix import read_pairs


def normalized(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))


def audit(random_path: Path, hard_path: Path, source: Path, output: Path) -> dict:
    original = json.loads(source.read_text(encoding="utf-8"))
    qas = {qa["question_id"]: qa for paper in original.values() for qa in paper["qas"]}
    random = {row["query_id"]: row for row in read_pairs(random_path) if row["split"] == "train"}
    hard = {row["query_id"]: row for row in read_pairs(hard_path) if row["split"] == "train"}
    if set(random) != set(hard) or not random or not set(random) <= set(qas):
        raise ValueError("训练问题集合或原始数据不一致")
    counts = Counter()
    for qid in sorted(random):
        spans = {
            normalized(span)
            for answer in qas[qid]["answers"]
            for span in answer["answer"].get("extractive_spans", [])
            if isinstance(span, str)
        }
        spans = {span for span in spans if len(span) >= 10 and len(span.split()) >= 3}
        if not spans:
            continue
        counts["questions_with_extractable_answer"] += 1
        for name, source_rows in (("random", random), ("hard", hard)):
            text = " " + normalized(source_rows[qid]["negative"]["text"]) + " "
            if any(" " + span + " " in text for span in spans):
                counts[name + "_contains_answer_string"] += 1
    result = {
        "train_questions": len(random),
        "counts": dict(counts),
        "input_sha256": {
            "random": sha256_file(random_path),
            "hard": sha256_file(hard_path),
            "qasper_train": sha256_file(source),
        },
        "scope": "training questions only; casefolded word-token exact match of extractive answers >=3 tokens",
        "limitation": "Answer-string overlap is only a weak risk indicator: it neither establishes nor excludes a false-negative label.",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("random", "hard", "source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.random, args.hard, args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
