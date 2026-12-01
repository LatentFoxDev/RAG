"""Check remote BGE scores against saved QASPER raw logits without calling an LLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.neural_ranker import rerank_remote

ROOT = Path(__file__).resolve().parents[1]
QUERY_ID = "0062ad4aed09a57d0ece6aa4b873f4a4bf65d165"


def find_row(path: Path, predicate):
    with path.open(encoding="utf-8") as stream:
        return next(row for line in stream if predicate(row := json.loads(line)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.005)
    args = parser.parse_args()
    reference = find_row(
        ROOT
        / "artifacts/qasper-study-results-20261102-v1/qasper-domain-heldout-v1/eval-random/per-query.jsonl",
        lambda row: row["query_id"] == QUERY_ID,
    )
    bundle = ROOT / "artifacts/qasper-diagnostic-train-20261101-v1"
    question = find_row(bundle / "queries.jsonl", lambda row: row["query_id"] == QUERY_ID)["question"]
    indices = [*range(8), 15]
    expected = {reference["candidate_ids"][i]: reference["scores"][i] for i in indices}
    with (bundle / "corpus.jsonl").open(encoding="utf-8") as stream:
        rows = {row["id"]: row for line in stream if (row := json.loads(line))["id"] in expected}
    if set(rows) != set(expected):
        raise ValueError("缺少 QASPER 固定原始片段")
    chunks = [rows[reference["candidate_ids"][i]] for i in indices]
    ranked = rerank_remote(
        question, chunks, args.url, args.token_file.read_text(encoding="utf-8").strip(), len(chunks)
    )
    actual = {row["id"]: row["neural_score"] for row in ranked}
    error = max(abs(actual[cid] - score) for cid, score in expected.items())
    if error > args.tolerance:
        raise ValueError(f"远程重排与历史实验原始分数不一致：max_abs_error={error:.6f}")
    print(
        json.dumps(
            {
                "status": "passed",
                "pairs": len(chunks),
                "max_abs_error": error,
                "model": ranked[0]["neural_model"],
                "note": "固定候选推理一致性，不代表整体检索效果。",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
