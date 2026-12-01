"""Post-hoc fixed-candidate CrossEncoder comparison for the QASPER multi-round pilot.

This is an exploratory follow-up on already observed validation questions. It
uses the recorded first-round candidates and makes no language-model API calls.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from research_agent.config import ROOT
from research_agent.learning.qasper_diagnose import digest, paper_chunks, reference_sets
from research_agent.learning.qasper_multiround_eval import score_selection
from research_agent.neural_ranker import rerank_local


def run(dataset: Path, source: Path, output: Path, model_dir: Path, device: str):
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    raw = (dataset / "qasper-dev-v0.3.json").read_bytes()
    if digest(raw) != protocol["dataset_sha256"]:
        raise ValueError("数据集与原多轮实验不一致。")
    input_bytes = (source / "per-question.jsonl").read_bytes()
    rows = [json.loads(line) for line in input_bytes.decode("utf-8").splitlines() if line.strip()]
    if [(r["paper_id"], r["question_id"]) for r in rows] != [
        (r["paper_id"], r["question_id"]) for r in protocol["papers"]
    ]:
        raise ValueError("输入问题集合与原实验协议不一致。")
    model_files = sorted(
        path
        for path in model_dir.iterdir()
        if path.is_file() and path.suffix in {".json", ".safetensors", ".txt", ".model"}
    )
    if not any(path.suffix == ".safetensors" for path in model_files):
        raise ValueError("缺少安全格式的重排模型权重。")
    output.mkdir(parents=True, exist_ok=False)
    ablation_protocol = {
        "source_per_question_sha256": digest(input_bytes),
        "source_protocol_sha256": digest((source / "protocol.json").read_bytes()),
        "dataset_sha256": digest(raw),
        "model_files_sha256": {path.name: digest(path.read_bytes()) for path in model_files},
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "ranker_sha256": digest((ROOT / "research_agent/neural_ranker.py").read_bytes()),
        "device": device,
        "scope": "post-hoc exploratory comparison; 12 already observed validation questions; English text only",
        "comparison": "rerank the frozen original top-100 candidates; same top-8 output budget as original and multi-round",
        "model_note": "pretrained MS MARCO CrossEncoder; no fine-tuning and no LLM calls",
    }
    (output / "protocol.json").write_text(
        json.dumps(ablation_protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    papers = json.loads(raw)
    values = []
    total_started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        paper = papers[row["paper_id"]]
        qa = next(item for item in paper["qas"] if item["question_id"] == row["question_id"])
        if qa["question"] != row["question"]:
            raise ValueError("问题内容与原始数据不一致。")
        chunks, paragraphs = paper_chunks(row["paper_id"], paper, 900, 120)
        references, _, disagreement = reference_sets(qa, paragraphs)
        if not references or disagreement:
            raise ValueError("参考证据资格发生变化。")
        by_id = {item["id"]: item for item in chunks}
        candidate_ids = row["baseline_candidates"]["selected_chunks"]
        if (
            len(candidate_ids) > 100
            or len(candidate_ids) != len(set(candidate_ids))
            or any(candidate not in by_id for candidate in candidate_ids)
            or candidate_ids[:8] != row["baseline"]["selected_chunks"]
        ):
            raise ValueError("固定候选不完整、重复或与首轮结果不一致。")
        started = time.perf_counter()
        reranked = rerank_local(
            qa["question"], [by_id[cid] for cid in candidate_ids], str(model_dir), 8, device
        )
        elapsed = round(time.perf_counter() - started, 3)
        scored = score_selection(
            [{"chunk_id": item["id"]} for item in reranked], by_id, references, paragraphs
        )
        values.append(
            {
                "paper_id": row["paper_id"],
                "question_id": row["question_id"],
                "baseline": row["baseline"],
                "multi_round": row["multi_round"],
                "cross_encoder": scored,
                "rerank_seconds_including_model_load": elapsed,
            }
        )
        print(f"固定候选重排 {index}/{len(rows)}。", flush=True)
    (output / "per-question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in values),
        encoding="utf-8",
    )
    summary = {
        "questions": len(values),
        "total_seconds_including_model_load": round(time.perf_counter() - total_started, 3),
    }
    for name in ("baseline", "multi_round", "cross_encoder"):
        summary[name] = {
            "complete": sum(row[name]["complete_annotated_set"] for row in values),
            "mean_fraction": statistics.mean(row[name]["best_reference_fraction"] for row in values),
            "wins_vs_baseline": sum(
                row[name]["complete_annotated_set"] and not row["baseline"]["complete_annotated_set"]
                for row in values
            ),
            "losses_vs_baseline": sum(
                row["baseline"]["complete_annotated_set"] and not row[name]["complete_annotated_set"]
                for row in values
            ),
        }
    summary["rerank_seconds_median_including_first_model_load"] = statistics.median(
        row["rerank_seconds_including_model_load"] for row in values
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.dataset, args.source, args.output, args.model_dir, args.device)


if __name__ == "__main__":
    main()
