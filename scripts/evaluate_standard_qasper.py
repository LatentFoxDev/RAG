"""Recompute standard paragraph-location metrics from saved QASPER rankings."""

import argparse
import hashlib
import json
from pathlib import Path

from research_agent.learning.standard_ranking_metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    corpus = ROOT / "artifacts/qasper-diagnostic-train-20261101-v1/corpus.jsonl"
    query = ROOT / "artifacts/qasper-diagnostic-train-20261101-v1/queries.jsonl"
    base = ROOT / "artifacts/qasper-study-results-20261102-v1/qasper-domain-heldout-v1"
    methods = {
        "bge_pretrained": base / "eval-base/per-query.jsonl",
        "bge_qasper_finetuned": base / "eval-random/per-query.jsonl",
    }
    result = evaluate(corpus, query, methods)
    paths = {"corpus": corpus, "queries": query, **methods}
    result["inputs_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
