"""Re-run failed initial controller calls for diagnostics, not effectiveness evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from research_agent.config import ROOT, Settings
from research_agent.learning.qasper_diagnose import digest, paper_chunks
from research_agent.llm import ModelClient
from research_agent.multi_round_retrieval import multi_round_search


async def run(dataset: Path, source: Path, output: Path):
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    raw = (dataset / "qasper-dev-v0.3.json").read_bytes()
    if digest(raw) != protocol["dataset_sha256"]:
        raise ValueError("数据集身份不一致。")
    input_bytes = (source / "per-question.jsonl").read_bytes()
    rows = [json.loads(line) for line in input_bytes.decode("utf-8").splitlines() if line.strip()]
    selected = [
        r for r in rows if r["trace"]["stop_reason"] == "model_error" and len(r["trace"]["rounds"]) == 1
    ]
    if not selected:
        raise ValueError("没有适合诊断的首轮模型失败。")
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "source_per_question_sha256": digest(input_bytes),
        "controller_sha256": digest((ROOT / "research_agent/multi_round_retrieval.py").read_bytes()),
        "adapter_sha256": digest((ROOT / "research_agent/llm.py").read_bytes()),
        "selection": "all prior model_error cases that stopped before any follow-up",
        "scope": "post-hoc stochastic diagnostics; follow-up retrieval intentionally repeats the first ranking",
        "question_ids": [row["question_id"] for row in selected],
    }
    (output / "protocol.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    papers = json.loads(raw)
    model = ModelClient(Settings())
    output_rows = []
    for row in selected:
        chunks, _ = paper_chunks(row["paper_id"], papers[row["paper_id"]], 900, 120)
        by_id = {chunk["id"]: chunk for chunk in chunks}
        baseline = []
        for rank, chunk_id in enumerate(row["baseline_candidates"]["selected_chunks"], 1):
            chunk = by_id[chunk_id]
            baseline.append(
                {
                    "id": f"chunk:{chunk_id}",
                    "kind": "chunk",
                    "document_id": chunk["document_id"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "quote": chunk["text"],
                    "chunk_id": chunk_id,
                    "locator": chunk["locator"],
                    "chunk_locator": chunk["locator"],
                    "ranks": {"text": rank},
                }
            )

        async def repeat_first(query):
            return baseline

        result = await multi_round_search(row["question"], baseline, repeat_first, model, limit=8)
        output_rows.append({"question_id": row["question_id"], "trace": result["trace"]})
        print(
            json.dumps(
                {
                    "question_id": row["question_id"],
                    "previous_stop": "model_error",
                    "new_stop": result["trace"]["stop_reason"],
                    "error_code": result["trace"]["error_code"],
                    "model_attempts": result["trace"]["model_attempts"],
                    "model_tokens": result["trace"]["model_tokens"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    (output / "per-question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output_rows), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.dataset, args.source, args.output))


if __name__ == "__main__":
    main()
