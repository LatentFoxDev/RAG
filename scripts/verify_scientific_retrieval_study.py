"""Recalculate saved 20/40, fusion and PeerQA comparisons without model access."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from research_agent.learning.scientific_window_eval import document_content, sorted_by_qwen

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts/scientific-retrieval-study-20261105"
RESULTS = STUDY / "scientific-eval-results-v1"
SOURCE = ROOT / "artifacts/multimodal-rerank-ablation-20261105/results"
PLANS = STUDY / "candidate-replay-fixed-v1/candidates.jsonl"
POLICIES = ("weighted_visual_2_text_1_top20", "reserve_one_per_route_top20", "mmr_text_jaccard_08_top20")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    result = {row["query_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate question in {path}")
    return result


def metrics(ranking, gold):
    if len(ranking) != len(set(ranking)) or not gold:
        raise ValueError("Invalid ranking or evidence labels")
    ideal = sorted(gold.values(), reverse=True)
    dcg5 = sum((2 ** gold.get(pid, 0) - 1) / math.log2(i + 2) for i, pid in enumerate(ranking[:5]))
    idcg5 = sum((2**value - 1) / math.log2(i + 2) for i, value in enumerate(ideal[:5]))
    return {
        "ndcg@5": dcg5 / idcg5,
        "hit@5": float(any(x in gold for x in ranking[:5])),
        "recall@20": len(set(ranking[:20]) & set(gold)) / len(gold),
    }


def main():
    queries = {q["query_id"]: q for q in read(SOURCE / "queries.json")}
    pages = {p["id"]: p for p in read(SOURCE / "pages.json")}
    plans = read_rows(PLANS)
    wp, fp = RESULTS / "window-40-v1", RESULTS / "fusion-score-v1"
    wproto, fproto = read(wp / "protocol.json"), read(fp / "protocol.json")
    if wproto["script_sha256"] != digest(ROOT / "research_agent/learning/scientific_window_eval.py"):
        raise ValueError("Window code hash differs from experiment")
    if fproto["script_sha256"] != digest(ROOT / "research_agent/learning/scientific_fusion_score.py"):
        raise ValueError("Fusion code hash differs from experiment")
    for name, expected in wproto["source_sha256"].items():
        if digest(SOURCE / name) != expected:
            raise ValueError(f"Source hash mismatch: {name}")
    if digest(wp / "image-sha256.json") != wproto["image_manifest_sha256"]:
        raise ValueError("Image manifest mismatch")
    if digest(PLANS) != next(
        value
        for key, value in fproto["input_sha256"].items()
        if key.endswith("candidate-replay-fixed-v1.jsonl")
    ):
        raise ValueError("Candidate-plan hash mismatch")
    windows = read_rows(wp / "scores-0.jsonl") | read_rows(wp / "scores-1.jsonl")
    fusion = read_rows(fp / "scores-0.jsonl") | read_rows(fp / "scores-1.jsonl")
    if set(windows) != set(queries) or set(fusion) != set(queries) or set(plans) != set(queries):
        raise ValueError("Incomplete question IDs")
    wsummary, fsummary = read(wp / "summary.json"), read(fp / "summary.json")
    observed = {"20": [], "40to20": [], "baseline": [], **{name: [] for name in POLICIES}}
    duplicate_score_questions = 0
    for qid in queries:
        q, w, f, plan = queries[qid], windows[qid], fusion[qid], plans[qid]["variants"]
        scored = w["scores"]
        if len(scored) != 40 or [r["id"] for r in scored] != [r["id"] for r in plan["rrf40"]]:
            raise ValueError("40-window candidate set mismatch")
        for length, label, key in ((20, "20", "ranking20"), (40, "40to20", "ranking40_to_20")):
            recalculated = sorted_by_qwen(scored[:length], [r["score"] for r in scored[:length]])
            if recalculated != w[key]:
                raise ValueError("Window result ranking mismatch")
            observed[label].append(metrics(recalculated, q["gold"]))
        if f["rankings"]["baseline"] != w["ranking20"]:
            raise ValueError("Fusion baseline differs from window baseline")
        observed["baseline"].append(metrics(f["rankings"]["baseline"], q["gold"]))
        score_details = f["score_details"]
        for row in scored:
            other = score_details[row["id"]]
            if row["score"] != other["score"] or row["input_text_sha256"] != other["input_text_sha256"]:
                raise ValueError("Cached score or input identity changed")
        duplicate_score_questions += len({r["score"] for r in scored[:20]}) < 20
        for policy in POLICIES:
            selected = plan[policy]
            for item in selected:
                content = document_content(item, pages[item["id"]])
                if (
                    hashlib.sha256(content.encode()).hexdigest()
                    != score_details[item["id"]]["input_text_sha256"]
                ):
                    raise ValueError("Candidate input text changed")
            actual = sorted_by_qwen(selected, [score_details[item["id"]]["score"] for item in selected])
            if actual != f["rankings"][policy]:
                raise ValueError("Fusion Qwen ranking mismatch")
            observed[policy].append(metrics(actual, q["gold"]))
    for label, data in observed.items():
        report = wsummary["metrics"][label] if label in ("20", "40to20") else fsummary["metrics"][label]
        for metric in ("ndcg@5", "hit@5", "recall@20"):
            value = sum(row[metric] for row in data) / len(data)
            if not math.isclose(value, report[metric], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Summary mismatch: {label} {metric}")
    peer = RESULTS / "peerqa-experiment-v1"
    for scope in ("known-paper", "corpus-wide"):
        actual = read(peer / f"comparison-{scope}.json")
        local = read(ROOT / f"artifacts/peerqa-evidence-audit-20261105/local-verify-{scope}.json")
        if actual != local:
            raise ValueError("PeerQA local/server comparison differs")
    print(
        json.dumps(
            {
                "verified_questions": len(queries),
                "window_arms": 2,
                "fusion_arms": 4,
                "peerqa_scopes": 2,
                "candidate_and_score_hashes": "verified",
                "questions_with_equal_Qwen_scores_in_top20": duplicate_score_questions,
                "note": "Recalculation does not retrain models, verify remote images, or establish generalization.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
