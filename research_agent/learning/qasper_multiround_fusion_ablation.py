"""Post-hoc fusion ablations on the exact queries from a completed QASPER pilot.

No new model API calls. Reconstruct all retrieval rankings and require an exact
match to the recorded baseline and production output before scoring labels.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from research_agent.config import ROOT
from research_agent.learning.qasper_diagnose import candidate_oracle, digest, paper_chunks, reference_sets
from research_agent.learning.qasper_multiround_eval import score_selection
from research_agent.local_embeddings import load_model
from research_agent.multi_round_retrieval import merge_rounds
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool
from research_agent.unified_retrieval import fuse_results


def sum_all_rounds(rounds, limit):
    scores, items = {}, {}
    for row in rounds:
        for rank, item in enumerate(row["results"], 1):
            items.setdefault(item["id"], item)
            scores[item["id"]] = scores.get(item["id"], 0.0) + 1 / (60 + rank)
    return [items[key] for key in sorted(items, key=lambda key: (-scores[key], key))[:limit]]


def reserve_first_and_followup(rounds, limit):
    if len(rounds) == 1:
        return rounds[0]["results"][:limit]
    selected = rounds[0]["results"][: limit // 2]
    seen = {item["id"] for item in selected}
    followups = merge_rounds([{"results": []}, *rounds[1:]], 100)
    for item in [*followups, *rounds[0]["results"]]:
        if item["id"] not in seen:
            selected.append(item)
            seen.add(item["id"])
        if len(selected) == limit:
            break
    return selected


def run(dataset: Path, source: Path, output: Path, model_dir: Path):
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    raw = (dataset / "qasper-dev-v0.3.json").read_bytes()
    if digest(raw) != protocol["dataset_sha256"]:
        raise ValueError("数据集身份不一致。")
    if digest((model_dir / "model.safetensors").read_bytes()) != protocol["encoder_weights_sha256"]:
        raise ValueError("向量模型身份不一致。")
    input_bytes = (source / "per-question.jsonl").read_bytes()
    rows = [json.loads(line) for line in input_bytes.decode("utf-8").splitlines() if line.strip()]
    if [(r["paper_id"], r["question_id"]) for r in rows] != [
        (r["paper_id"], r["question_id"]) for r in protocol["papers"]
    ]:
        raise ValueError("问题集合不一致。")
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "source_protocol_sha256": digest((source / "protocol.json").read_bytes()),
        "source_per_question_sha256": digest(input_bytes),
        "dataset_sha256": digest(raw),
        "encoder_sha256": protocol["encoder_weights_sha256"],
        "retrieval_sha256": digest((ROOT / "research_agent/retrieval.py").read_bytes()),
        "fusion_sha256": digest(Path(__file__).read_bytes()),
        "selection": "fixed original queries and controller-produced followups; no new model calls",
        "interpretation": "post-hoc exploration of previously observed validation data; not an independent test",
        "candidate_oracle": "known labels used only after scoring to measure best possible set; not a real method",
    }
    (output / "protocol.json").write_text(
        json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("正在重建固定候选和逐轮排名。", flush=True)
    encoder = load_model(model_dir, 4)
    papers = json.loads(raw)
    values = []
    for index, row in enumerate(rows, 1):
        paper = papers[row["paper_id"]]
        qa = next(item for item in paper["qas"] if item["question_id"] == row["question_id"])
        if qa["question"] != row["question"]:
            raise ValueError("问题内容不一致。")
        chunks, paragraphs = paper_chunks(row["paper_id"], paper, 900, 120)
        references, _, disagree = reference_sets(qa, paragraphs)
        if not references or disagree:
            raise ValueError("参考证据资格发生变化。")
        by_id = {chunk["id"]: chunk for chunk in chunks}
        snapshot = LexicalSnapshot(chunks)
        embeddings = encoder.encode(
            [chunk["title"] + "\n" + chunk["text"] for chunk in chunks],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        rounds = []
        raw_rankings = []
        for trace_round in row["trace"]["rounds"]:
            query = trace_round["query"]
            vector = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            scores = [max(-1.0, min(1.0, float(value))) for value in embeddings @ vector]
            pool = candidate_pool(query, chunks, scores, candidate_limit=100, snapshot=snapshot)
            ranked = rank_pool(pool, 100, "rrf")
            raw_rankings.append(ranked)
            rounds.append({"query": query, "results": fuse_results(ranked, [], [], [], limit=100)})
        original_ids = [item["chunk_id"] for item in rounds[0]["results"]]
        if original_ids != row["baseline_candidates"]["selected_chunks"]:
            raise ValueError("首轮候选顺序与已记录实验不一致，停止比较。")
        production = merge_rounds(rounds, 8)
        if [item["chunk_id"] for item in production] != row["multi_round"]["selected_chunks"]:
            raise ValueError("重建的多轮输出与已记录实验不一致，停止比较。")
        variants = {
            "baseline": rounds[0]["results"][:8],
            "best_followup": production,
            "sum_all_rounds": sum_all_rounds(rounds, 8),
            "reserve_4_4": reserve_first_and_followup(rounds, 8),
        }
        evaluated = {
            name: score_selection(items, by_id, references, paragraphs) for name, items in variants.items()
        }
        oracle = candidate_oracle(references, raw_rankings[0], paragraphs, 8, 10**9, len)
        values.append(
            {
                "paper_id": row["paper_id"],
                "question_id": row["question_id"],
                "rounds": len(rounds),
                "variants": evaluated,
                "known_label_oracle": oracle,
            }
        )
        print(f"完成固定查询消融 {index}/{len(rows)}。", flush=True)
    (output / "per-question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in values),
        encoding="utf-8",
    )
    summary = {"questions": len(values), "questions_with_followup": sum(row["rounds"] > 1 for row in values)}
    for name in ("baseline", "best_followup", "sum_all_rounds", "reserve_4_4"):
        summary[name] = {
            "complete": sum(row["variants"][name]["complete_annotated_set"] for row in values),
            "mean_fraction": statistics.mean(
                row["variants"][name]["best_reference_fraction"] for row in values
            ),
        }
    summary["known_label_oracle_at_8"] = sum(
        row["known_label_oracle"]["possible_with_top_k"] for row in values
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.source, args.output, args.model_dir)


if __name__ == "__main__":
    main()
