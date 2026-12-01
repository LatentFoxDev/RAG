"""Compare two independently evaluated checkpoints on the same QASPER holdout candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qasper_hybrid_ce_study import sha256_file
from .qasper_rerank import paired_summary


def compare(before: Path, after: Path, output: Path) -> dict:
    def read(directory):
        report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        path = directory / "per-query.jsonl"
        if sha256_file(path) != report["per_query_sha256"]:
            raise ValueError("逐题结果哈希不一致")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != report["questions"] or len({row["query_id"] for row in rows}) != len(rows):
            raise ValueError("逐题结果不完整或重复")
        return report, {row["query_id"]: row for row in rows}

    base_report, base = read(before)
    other_report, other = read(after)
    if base_report["reference_candidates_sha256"] != other_report["reference_candidates_sha256"] or set(
        base
    ) != set(other):
        raise ValueError("两个模型的固定候选或问题不一致")
    paragraph, highlight = [], []
    for qid in sorted(base):
        left, right = base[qid], other[qid]
        if (
            left["paper_id"] != right["paper_id"]
            or left["candidate_ids"] != right["candidate_ids"]
            or left["rrf"] != right["rrf"]
            or left["highlight_eligible"] != right["highlight_eligible"]
        ):
            raise ValueError("两组逐题数据、原始排序或资格不一致")
        paragraph.append(
            {
                "paper_id": left["paper_id"],
                "eligible_for_primary_summary": True,
                "bm25": left["reranked"],
                "cross_encoder": right["reranked"],
            }
        )
        if left["highlight_eligible"]:
            highlight.append(
                {
                    "paper_id": left["paper_id"],
                    "eligible_for_primary_summary": True,
                    "bm25": {**left["reranked"], "context": left["reranked"]["highlight"]},
                    "cross_encoder": {**right["reranked"], "context": right["reranked"]["highlight"]},
                }
            )
    result = {
        "scope": "paper-heldout subset of QASPER official train; identical hybrid candidates; not official test",
        "left_model": base_report["model"],
        "right_model": other_report["model"],
        "questions": len(base),
        "candidate_file_sha256": base_report["reference_candidates_sha256"],
        "internal_names": "paired_summary bm25 means left checkpoint; cross_encoder means right checkpoint",
        "paragraph": paired_summary(paragraph),
        "highlight": paired_summary(highlight) if highlight else None,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.before, args.after, args.output)
    print(json.dumps({"questions": result["questions"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
