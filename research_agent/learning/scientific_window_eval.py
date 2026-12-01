"""Compare 20 vs 40 fused page candidates with the same Qwen reranker.

This offline, previously-inspected ViDoRe test split is exploratory. Both
arms score candidates afresh; the 40 arm is re-sorted and returns 20 pages.
No reference labels are read by the selection or scoring functions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from research_agent.learning.multimodal_rerank_ablation import ranked_metrics
from research_agent.unified_retrieval import fuse_results

SOURCE_FILES = (
    "protocol.json",
    "queries.json",
    "pages.json",
    "text-candidates.jsonl",
    "visual-candidates.jsonl",
    "results-shard-0.jsonl",
    "results-shard-1.jsonl",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> dict[int, dict]:
    result = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                qid = row["query_id"]
                if qid in result:
                    raise ValueError(f"Duplicate query {qid} in {path}")
                result[qid] = row
    return result


def write(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def sorted_by_qwen(candidates: list[dict], scores: list[float], output_limit=20) -> list[str]:
    if len(scores) != len(candidates) or any(not math.isfinite(float(v)) for v in scores):
        raise ValueError("Invalid Qwen scores")
    ids = [item["id"] for item in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidates")
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), i))
    return [ids[i] for i in order[:output_limit]]


def document_content(candidate: dict, page: dict) -> str:
    if candidate.get("kind") != "page" or candidate.get("id") != page.get("id"):
        raise ValueError("Candidate is not a verified page")
    text = candidate.get("quote") or page.get("text", "")
    return f"{candidate.get('title', '')[:500]}\n{text[:4000]}"


def load_inputs(source: Path):
    pages = read(source / "pages.json")
    queries = {q["query_id"]: q for q in read(source / "queries.json")}
    text = read_rows(source / "text-candidates.jsonl")
    visual = read_rows(source / "visual-candidates.jsonl")
    first, second = read_rows(source / "results-shard-0.jsonl"), read_rows(source / "results-shard-1.jsonl")
    if set(first) & set(second):
        raise ValueError("Previous shards overlap")
    previous = first | second
    if set(queries) != set(text) or set(queries) != set(visual) or set(queries) != set(previous):
        raise ValueError("Input query identities differ")
    if len(queries) != 215 or len(pages) != 1360:
        raise ValueError("Unexpected data size")
    return pages, queries, text, visual, previous


def build_candidates(pages, text, visual, previous):
    fused = fuse_results(text["bge"], pages, visual["raw"], [], limit=40)
    if len(fused) != 40 or any(item["kind"] != "page" for item in fused):
        raise ValueError("Expected 40 page-mappable candidates")
    if [item["id"] for item in fused[:20]] != previous["fused_before_qwen"]["C"]:
        raise ValueError("Frozen baseline window does not match original experiment")
    return fused


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    pages, queries, text, visual, previous = load_inputs(args.source)
    for qid in queries:
        build_candidates(pages, text[qid], visual[qid], previous[qid])
    source_protocol = read(args.source / "protocol.json")
    model_weight = args.qwen / "model.safetensors"
    weight_hash = digest(model_weight)
    if weight_hash != source_protocol["model_weight_sha256"]["multimodal_reranker"]:
        raise ValueError("Qwen weights do not match the previous study")
    image_hashes = {}
    for page in pages:
        cid = str(page["corpus_id"])
        image_hash = digest(args.source / "page-images" / f"{cid}.img")
        with np.load(args.source / "visual-vectors" / f"{cid}.npz", allow_pickle=False) as saved:
            if str(saved["image_sha256"]) != image_hash:
                raise ValueError(f"Page image changed since visual index construction: {cid}")
        image_hashes[cid] = image_hash
    write(args.output / "image-sha256.json", image_hashes)
    input_hash = {name: digest(args.source / name) for name in SOURCE_FILES}
    protocol = {
        "purpose": "exploratory same-candidate Qwen-window study on previously examined ViDoRe sample",
        "questions": len(queries),
        "pages": len(pages),
        "source_sha256": input_hash,
        "script_sha256": digest(Path(__file__)),
        "model_weight_sha256": weight_hash,
        "image_manifest_sha256": digest(args.output / "image-sha256.json"),
        "model_weight_size": model_weight.stat().st_size,
        "model_weight_mtime_ns": model_weight.stat().st_mtime_ns,
        "quantization": "nf4",
        "image_max_pixels": 600 * 600,
        "shared_text": "Qwen receives title plus selected quote or page text, max 4000 chars",
        "original_candidates": "same prior text BGE and ColSmol raw candidates, RRF k=60",
        "arm20": "Qwen score RRF top20, output 20",
        "arm40": "Qwen score RRF top40, output 20",
        "selection": "gold labels not used in candidate construction or scoring",
        "qwen_latency": "sum per pair synchronized warm wall time; not service end-to-end",
        "limitations": [
            "two English textbooks; test set previously inspected",
            "standard metrics count unjudged as zero; not human-confirmed negatives",
            "labels are accessed only in final evaluation, not model inputs",
            "answers are not generated; experiment cannot prove answer improvement",
        ],
    }
    write(args.output / "protocol.json", protocol)
    print(f"Frozen {len(queries)} questions and Qwen identity", flush=True)


def verify_protocol(args):
    protocol = read(args.output / "protocol.json")
    if protocol["script_sha256"] != digest(Path(__file__)):
        raise ValueError("Experiment script changed since protocol was frozen")
    if protocol["image_manifest_sha256"] != digest(args.output / "image-sha256.json"):
        raise ValueError("Page image manifest changed since protocol was frozen")
    for name, expected in protocol["source_sha256"].items():
        if digest(args.source / name) != expected:
            raise ValueError(f"Source changed since protocol was frozen: {name}")
    stat = (args.qwen / "model.safetensors").stat()
    if stat.st_size != protocol["model_weight_size"] or stat.st_mtime_ns != protocol["model_weight_mtime_ns"]:
        raise ValueError("Qwen weights changed since protocol was frozen")
    return protocol


def score(args):
    from io import BytesIO

    import torch
    from PIL import Image

    from research_agent.multimodal_reranker import QwenVLReranker

    verify_protocol(args)
    pages, queries, texts, visuals, previous = load_inputs(args.source)
    image_hashes = read(args.output / "image-sha256.json")
    page_map = {p["id"]: p for p in pages}
    assigned = [qid for qid in sorted(queries) if qid % args.shards == args.shard]
    target = args.output / f"scores-{args.shard}.jsonl"
    done = read_rows(target) if target.exists() else {}
    if not set(done) <= set(assigned):
        raise ValueError("Shard contains mismatched questions")
    torch.set_num_threads(4)
    model = QwenVLReranker(str(args.qwen), device="cuda", batch_size=1, quantization="nf4")
    with Image.open(args.source / "page-images" / f"{pages[0]['corpus_id']}.img") as image:
        model.predict({"text": "warm up"}, [{"image": image.convert("RGB"), "text": "warm up"}])
    print(f"Shard {args.shard} warm; pending {len(assigned) - len(done)}", flush=True)
    with target.open("a", encoding="utf-8") as f:
        for qid in assigned:
            if qid in done:
                continue
            query = queries[qid]["query"]  # Gold labels are never read in this phase.
            fused = build_candidates(pages, texts[qid], visuals[qid], previous[qid])
            scored = []
            for index, item in enumerate(fused, 1):
                page = page_map[item["id"]]
                content = document_content(item, page)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                image_bytes = (args.source / "page-images" / f"{page['corpus_id']}.img").read_bytes()
                if hashlib.sha256(image_bytes).hexdigest() != image_hashes[str(page["corpus_id"])]:
                    raise ValueError("Page image does not match the frozen image manifest")
                with Image.open(BytesIO(image_bytes)) as image:
                    document = {"image": image.convert("RGB"), "text": content}
                val = float(model.predict({"text": query}, [document])[0])
                torch.cuda.synchronize()
                seconds = time.perf_counter() - t0
                if not math.isfinite(val):
                    raise ValueError("Non-finite model score")
                scored.append(
                    {
                        "id": item["id"],
                        "input_text_sha256": hashlib.sha256(content.encode()).hexdigest(),
                        "rrf_rank": index,
                        "score": val,
                        "seconds": seconds,
                    }
                )
            scores = [row["score"] for row in scored]
            row = {
                "query_id": qid,
                "model_identity": model.identity,
                "scores": scored,
                "ranking20": sorted_by_qwen(fused[:20], scores[:20]),
                "ranking40_to_20": sorted_by_qwen(fused, scores),
            }
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            done[qid] = row
            print(f"Shard {args.shard}: {len(done)}/{len(assigned)}; query={qid}", flush=True)


def analyze(args):
    verify_protocol(args)
    _, queries, _, _, previous = load_inputs(args.source)
    results = {}
    for shard in range(args.shards):
        chunk = read_rows(args.output / f"scores-{shard}.jsonl")
        if set(results) & set(chunk):
            raise ValueError("Shards overlap")
        results.update(chunk)
    if set(results) != set(queries):
        raise ValueError(f"Scoring incomplete: {len(results)}/{len(queries)}")
    records = []
    for qid, query in sorted(queries.items()):
        result = results[qid]
        scores = result["scores"]
        if len(scores) != 40 or [x["rrf_rank"] for x in scores] != list(range(1, 41)):
            raise ValueError("Score record is malformed")
        raw = [x["id"] for x in scores]
        if sorted_by_qwen(scores[:20], [s["score"] for s in scores[:20]]) != result["ranking20"]:
            raise ValueError("20-window ranking mismatch")
        if sorted_by_qwen(scores, [s["score"] for s in scores]) != result["ranking40_to_20"]:
            raise ValueError("40-window ranking mismatch")
        gold = query["gold"]
        labels2 = {pid for pid, grade in gold.items() if grade == 2}
        ranks = {"20": result["ranking20"], "40to20": result["ranking40_to_20"]}
        metric = {
            name: {
                f"{metric}@{k}": value
                for k in (1, 5, 10, 20)
                for metric, value in ranked_metrics(rank, gold, k).items()
            }
            for name, rank in ranks.items()
        }
        prev = previous[qid]["rerank_details"]["C"]
        prev_by_id = {item["id"]: item["score"] for item in prev}
        if set(prev_by_id) != set(raw[:20]):
            raise ValueError("Previous Qwen candidate identity mismatch")
        records.append(
            {
                "query_id": qid,
                "source_documents": query["source_documents"],
                "content_types": query["content_types"],
                "metrics": metric,
                "candidate_recall_at_40": ranked_metrics(raw, gold, 40)["recall"],
                "complete_grade2": {
                    name: bool(set(rank) & labels2) if labels2 else None for name, rank in ranks.items()
                },
                "seconds": {
                    "20": sum(s["seconds"] for s in scores[:20]),
                    "40to20": sum(s["seconds"] for s in scores),
                },
                "previous_max_abs_score_diff": max(
                    abs(prev_by_id[s["id"]] - s["score"]) for s in scores[:20]
                ),
                "previous_ranking_equal": result["ranking20"] == previous[qid]["rankings"]["C"],
            }
        )
    keys = ("hit@1", "hit@5", "recall@5", "recall@20", "ndcg@5", "ndcg@10", "mrr@10")
    summary = {
        "questions": len(records),
        "metrics": {
            v: {k: float(np.mean([r["metrics"][v][k] for r in records])) for k in keys}
            for v in ("20", "40to20")
        },
        "candidate_recall_at_40": float(np.mean([r["candidate_recall_at_40"] for r in records])),
        "complete_grade2": {},
        "latency_seconds": {},
        "differences": {},
        "previous_ranking_exact_match_count": sum(r["previous_ranking_equal"] for r in records),
        "previous_max_abs_score_diff": max(r["previous_max_abs_score_diff"] for r in records),
        "limits": [
            "exploratory previously inspected two-book dataset",
            "question bootstrap conditional on these documents; not a new-document interval",
            "latency excludes retrieval, model load, network, generation and queueing",
        ],
    }
    rng = np.random.default_rng(20261105)
    for v in ("20", "40to20"):
        complete = [r["complete_grade2"][v] for r in records if r["complete_grade2"][v] is not None]
        times = [r["seconds"][v] for r in records]
        summary["complete_grade2"][v] = {"covered": sum(complete), "eligible": len(complete)}
        summary["latency_seconds"][v] = {
            "mean": float(np.mean(times)),
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
        }
    for k in ("ndcg@5", "hit@5", "recall@5", "recall@20"):
        delta = np.array([r["metrics"]["40to20"][k] - r["metrics"]["20"][k] for r in records])
        sample = np.mean(delta[rng.integers(0, len(delta), size=(10000, len(delta)))], axis=1)
        summary["differences"][k] = {
            "mean": float(delta.mean()),
            "conditional_question_bootstrap_95": [float(v) for v in np.percentile(sample, (2.5, 97.5))],
            "improved": int((delta > 0).sum()),
            "unchanged": int((delta == 0).sum()),
            "worsened": int((delta < 0).sum()),
        }
    write(args.output / "per-query-metrics.json", records)
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "analyze"))
    for name in ("source", "output", "qwen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    {"prepare": prepare, "score": score, "analyze": analyze}[args.phase](args)


if __name__ == "__main__":
    main()
