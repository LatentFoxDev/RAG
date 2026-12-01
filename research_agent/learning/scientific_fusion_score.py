"""Score fixed fusion policies with matched Qwen inputs and frozen candidates.

The 215-question two-book set has already been inspected. Results are strictly
exploratory; there is no parameter selection, human judging or answer generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from io import BytesIO
from pathlib import Path

import numpy as np

from research_agent.learning.multimodal_rerank_ablation import ranked_metrics
from research_agent.learning.scientific_window_eval import (
    digest,
    document_content,
    read,
    read_rows,
    sorted_by_qwen,
    write,
)

POLICIES = ("weighted_visual_2_text_1_top20", "reserve_one_per_route_top20", "mmr_text_jaccard_08_top20")


def verify_row(row, pages):
    if set(row) != {"query_id", "variants"}:
        raise ValueError("Candidate plans must not include labels or other fields")
    variants = row["variants"]
    if not set(POLICIES) | {"rrf20", "rrf40"} <= set(variants):
        raise ValueError("Missing candidate variants")
    for name, selected in variants.items():
        size = 40 if name == "rrf40" else 20
        if len(selected) != size or len({item["id"] for item in selected}) != size:
            raise ValueError("Candidate policy has incorrect size or duplicates")
        for item in selected:
            if item["id"] not in pages:
                raise ValueError("Candidate page does not exist")
            document_content(item, pages[item["id"]])
    if [r["id"] for r in variants["rrf20"]] != [r["id"] for r in variants["rrf40"][:20]]:
        raise ValueError("RRF40 does not preserve the RRF20 prefix")


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    source_protocol = read(args.window / "protocol.json")
    window_summary = read(args.window / "summary.json")
    if window_summary["questions"] != 215:
        raise ValueError("Previous 40-window scoring is not complete")
    plans = read_rows(args.candidates)
    pages = {p["id"]: p for p in read(args.source / "pages.json")}
    queries = {q["query_id"] for q in read(args.source / "queries.json")}
    if len(plans) != 215 or set(plans) != queries:
        raise ValueError("Candidate plans do not match all questions")
    windows = read_rows(args.window / "scores-0.jsonl") | read_rows(args.window / "scores-1.jsonl")
    if set(windows) != queries:
        raise ValueError("Missing 40-window score rows")
    cached = 0
    required = 0
    for qid, row in plans.items():
        verify_row(row, pages)
        prior = windows[qid]["scores"]
        if [r["id"] for r in prior] != [r["id"] for r in row["variants"]["rrf40"]]:
            raise ValueError("40-window candidate ranks do not match")
        score_cache = {item["id"]: item for item in prior}
        for policy in POLICIES:
            for item in row["variants"][policy]:
                required += 1
                if item["id"] in score_cache:
                    content = document_content(item, pages[item["id"]])
                    if (
                        hashlib.sha256(content.encode()).hexdigest()
                        != score_cache[item["id"]]["input_text_sha256"]
                    ):
                        raise ValueError("Shared page was associated with a different Qwen text input")
                    cached += 1
    qwen_weight = args.qwen / "model.safetensors"
    if digest(qwen_weight) != source_protocol["model_weight_sha256"]:
        raise ValueError("Qwen checkpoint does not match the baseline")
    inputs = {
        str(path): digest(path)
        for path in [
            args.candidates,
            args.source / "queries.json",
            args.source / "pages.json",
            args.window / "protocol.json",
            args.window / "image-sha256.json",
            args.window / "scores-0.jsonl",
            args.window / "scores-1.jsonl",
        ]
    }
    stat = qwen_weight.stat()
    protocol = {
        "purpose": "exploratory same-budget fusion comparison after Qwen",
        "questions": len(plans),
        "unique_policy_pair_references": required,
        "references_covered_by_frozen_40_scores": cached,
        "input_sha256": inputs,
        "script_sha256": digest(Path(__file__)),
        "qwen_weight_sha256": source_protocol["model_weight_sha256"],
        "qwen_size": stat.st_size,
        "qwen_mtime_ns": stat.st_mtime_ns,
        "baseline": "same text/visual RRF top20 -> Qwen -> top20",
        "policies": {
            "weighted_visual_2_text_1_top20": "weighted visual=2 text=1 RRF, top20",
            "reserve_one_per_route_top20": "at most one single-route page reserved per route, top20",
            "mmr_text_jaccard_08_top20": "text-only Jaccard MMR, relevance weight 0.8, top20",
        },
        "reuse": "40-window scores reused only for matching query, page and exact text hash; "
        "missing page-inputs scored with identical Qwen checkpoint and settings",
        "preflight": "rescore three cached pairs per worker; require absolute equality tolerance 1e-6",
        "limitations": [
            "two previously inspected English textbooks",
            "methods chosen after seeing data",
            "unjudged not necessarily irrelevant",
            "no answer generation or external holdout",
            "reused per-pair timings are not an end-to-end service benchmark",
        ],
    }
    write(args.output / "protocol.json", protocol)
    print(
        f"Frozen {len(plans)} plans; {cached}/{required} policy inputs match the existing 40-window cache",
        flush=True,
    )


def verify(args):
    protocol = read(args.output / "protocol.json")
    if digest(Path(__file__)) != protocol["script_sha256"]:
        raise ValueError("Study code changed after protocol freeze")
    for name, sha in protocol["input_sha256"].items():
        if digest(Path(name)) != sha:
            raise ValueError(f"Frozen input changed: {name}")
    stat = (args.qwen / "model.safetensors").stat()
    if stat.st_size != protocol["qwen_size"] or stat.st_mtime_ns != protocol["qwen_mtime_ns"]:
        raise ValueError("Qwen checkpoint changed after protocol freeze")
    return protocol


def score(args):
    import torch
    from PIL import Image

    from research_agent.multimodal_reranker import QwenVLReranker

    verify(args)
    plans = read_rows(args.candidates)
    pages = {p["id"]: p for p in read(args.source / "pages.json")}
    queries = {q["query_id"]: q["query"] for q in read(args.source / "queries.json")}
    image_hashes = read(args.window / "image-sha256.json")
    base_scores = read_rows(args.window / "scores-0.jsonl") | read_rows(args.window / "scores-1.jsonl")
    assigned = [qid for qid in sorted(plans) if qid % args.shards == args.shard]
    path = args.output / f"scores-{args.shard}.jsonl"
    done = read_rows(path) if path.exists() else {}
    if not set(done) <= set(assigned):
        raise ValueError("Output shard contains unrelated queries")
    torch.set_num_threads(4)
    model = QwenVLReranker(str(args.qwen), device="cuda", batch_size=1, quantization="nf4")

    def predict(qid, item):
        page = pages[item["id"]]
        content = document_content(item, page)
        payload = (args.source / "page-images" / f"{page['corpus_id']}.img").read_bytes()
        if hashlib.sha256(payload).hexdigest() != image_hashes[str(page["corpus_id"])]:
            raise ValueError("Page image changed")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with Image.open(BytesIO(payload)) as image:
            document = {"image": image.convert("RGB"), "text": content}
        value = float(model.predict({"text": queries[qid]}, [document])[0])
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not math.isfinite(value):
            raise ValueError("Non-finite Qwen score")
        return value, seconds

    # Score a warm-up, then explicitly verify the cache against independent inference.
    qid = assigned[0]
    first = plans[qid]["variants"]["rrf40"]
    predict(qid, first[0])
    old = {row["id"]: row for row in base_scores[qid]["scores"]}
    diffs = []
    for i in (0, 10, 30):
        value, _ = predict(qid, first[i])
        diffs.append(abs(value - old[first[i]["id"]]["score"]))
    if max(diffs) > 1e-6:
        raise ValueError(f"Cached Qwen scores do not reproduce within tolerance; max diff={max(diffs)}")
    print(f"Shard {args.shard}: score-cache preflight passed; max diff={max(diffs)}", flush=True)
    with path.open("a", encoding="utf-8") as out:
        for qid in assigned:
            if qid in done:
                continue
            variants = plans[qid]["variants"]
            cache = {entry["id"]: entry for entry in base_scores[qid]["scores"]}
            newly = 0
            for policy in POLICIES:
                for item in variants[policy]:
                    content = document_content(item, pages[item["id"]])
                    text_hash = hashlib.sha256(content.encode()).hexdigest()
                    if item["id"] in cache:
                        if cache[item["id"]]["input_text_sha256"] != text_hash:
                            raise ValueError("Cached model input differs")
                    else:
                        value, seconds = predict(qid, item)
                        cache[item["id"]] = {
                            "id": item["id"],
                            "input_text_sha256": text_hash,
                            "score": value,
                            "seconds": seconds,
                        }
                        newly += 1
            ranking = {
                policy: sorted_by_qwen(
                    variants[policy], [cache[item["id"]]["score"] for item in variants[policy]]
                )
                for policy in POLICIES
            }
            ranking["baseline"] = base_scores[qid]["ranking20"]
            row = {
                "query_id": qid,
                "rankings": ranking,
                "additional_pairs_scored": newly,
                "score_details": {key: cache[key] for key in sorted(cache)},
            }
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            done[qid] = row
            if len(done) % 10 == 0 or len(done) == len(assigned):
                print(
                    f"Shard {args.shard}: {len(done)}/{len(assigned)}; last additional pairs={newly}",
                    flush=True,
                )


def analyze(args):
    verify(args)
    queries = {q["query_id"]: q for q in read(args.source / "queries.json")}
    first = read_rows(args.output / "scores-0.jsonl")
    second = read_rows(args.output / "scores-1.jsonl")
    if set(first) & set(second):
        raise ValueError("Result shards overlap")
    results = first | second
    if set(results) != set(queries):
        raise ValueError("Incomplete result shards")
    output = []
    for qid in sorted(queries):
        q, r = queries[qid], results[qid]
        metrics = {
            name: {
                f"{key}@{k}": value
                for k in (1, 5, 10, 20)
                for key, value in ranked_metrics(ranking, q["gold"], k).items()
            }
            for name, ranking in r["rankings"].items()
        }
        complete = {pid for pid, grade in q["gold"].items() if grade == 2}
        output.append(
            {
                "query_id": qid,
                "metrics": metrics,
                "source_documents": q["source_documents"],
                "complete": {
                    name: bool(set(rank) & complete) if complete else None
                    for name, rank in r["rankings"].items()
                },
            }
        )
    variants = ("baseline", *POLICIES)
    metrics = ("hit@1", "hit@5", "recall@5", "recall@20", "ndcg@5", "ndcg@10", "mrr@10")
    summary = {
        "questions": len(output),
        "metrics": {
            v: {k: float(np.mean([row["metrics"][v][k] for row in output])) for k in metrics}
            for v in variants
        },
        "complete_grade2": {},
        "differences": {},
        "limitations": [
            "post-hoc previously inspected two-book corpus; illustrative policies",
            "question bootstrap conditional on these two books",
            "unjudged pages unknown",
            "no final answer generation; no generalization or deployment claim",
        ],
    }
    rng = np.random.default_rng(20261105)
    for v in variants:
        complete = [r["complete"][v] for r in output if r["complete"][v] is not None]
        summary["complete_grade2"][v] = {"covered": sum(complete), "eligible": len(complete)}
    for v in POLICIES:
        summary["differences"][v] = {}
        for key in ("ndcg@5", "recall@20", "hit@5"):
            delta = np.array([r["metrics"][v][key] - r["metrics"]["baseline"][key] for r in output])
            samples = np.mean(delta[rng.integers(0, len(delta), size=(10000, len(delta)))], axis=1)
            summary["differences"][v][key] = {
                "mean": float(delta.mean()),
                "conditional_question_bootstrap_95": [float(x) for x in np.percentile(samples, (2.5, 97.5))],
                "improved": int((delta > 0).sum()),
                "unchanged": int((delta == 0).sum()),
                "worsened": int((delta < 0).sum()),
            }
    write(args.output / "per-query-metrics.json", output)
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "analyze"))
    for name in ("source", "window", "candidates", "output", "qwen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards != 2 or not 0 <= args.shard < args.shards:
        parser.error("This frozen replay requires two shards")
    {"prepare": prepare, "score": score, "analyze": analyze}[args.phase](args)


if __name__ == "__main__":
    main()
