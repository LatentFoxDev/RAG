"""Paired BF16-vs-NF4 page scores with frozen image-then-text order (v2).

The sample is hashed from question IDs after previous results were examined.
Both models see exactly the same 40 frozen candidates and bounded page images.
V1 is retained separately: reversing dictionary insertion order changes the
model's multimodal content sequence and cannot reproduce the original scores.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from io import BytesIO
from pathlib import Path

import numpy as np

import research_agent.learning.scientific_window_eval as window_module
import research_agent.multimodal_reranker as reranker_module
import research_agent.unified_retrieval as fusion_module
from research_agent.learning.scientific_window_eval import (
    SOURCE_FILES,
    build_candidates,
    digest,
    document_content,
    load_inputs,
    read,
    read_rows,
    sorted_by_qwen,
    write,
)
from research_agent.multimodal_reranker import PROMPT

SAMPLE_SIZE = 48
SAMPLE_SALT = "scientific-precision-20261105-v1"
MIN_PIXELS, MAX_PIXELS = 28 * 28, 600 * 600
NF4_ATOL = 1e-5
MODEL_CONFIGS = (
    "config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_LogitScore/config.json",
)


def dependency_hashes():
    return {
        name: digest(Path(module.__file__))
        for name, module in (
            ("window", window_module),
            ("multimodal_reranker", reranker_module),
            ("fusion", fusion_module),
        )
    }


def runtime_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "transformers", "sentence-transformers", "bitsandbytes", "Pillow", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def sample_questions(qids, size=SAMPLE_SIZE):
    ids = list(qids)
    if len(ids) != len(set(ids)) or not 0 < size <= len(ids):
        raise ValueError("Invalid question set or sample size")
    return sorted(ids, key=lambda qid: (hashlib.sha256(f"{SAMPLE_SALT}:{qid}".encode()).hexdigest(), qid))[
        :size
    ]


def score_statistics(scores):
    values = [float(s) for s in scores]
    if len(values) != 40 or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected exactly 40 finite scores")
    ordered = sorted(values, reverse=True)
    return {
        "unique_scores": len(set(values)),
        "duplicate_scores": len(values) - len(set(values)),
        "all_equal": len(set(values)) == 1,
        "tie_crossing_rank20": ordered[19] == ordered[20],
    }


def validate_saved(query, row):
    """Recompute identity, scores, rankings and tie statistics on resume/merge."""
    candidates = query["candidates"]
    ids = [{"id": c["id"]} for c in candidates]
    expected_nf4 = [c["nf4_score"] for c in candidates]
    if row.get("query_id") != query["query_id"] or row.get("candidate_ids") != [c["id"] for c in candidates]:
        raise ValueError("Saved query or candidate IDs differ from plan")
    if row.get("nf4_scores") != expected_nf4:
        raise ValueError("Saved NF4 scores differ from frozen plan")
    nf4, bf16 = row.get("nf4_scores"), row.get("bf16_scores")
    if not isinstance(bf16, list):
        raise ValueError("Saved BF16 scores missing")
    if (
        row.get("ranking_nf4_20") != sorted_by_qwen(ids, nf4)
        or row.get("ranking_bf16_20") != sorted_by_qwen(ids, bf16)
        or row.get("nf4_ties") != score_statistics(nf4)
        or row.get("bf16_ties") != score_statistics(bf16)
    ):
        raise ValueError("Saved ranking or tie statistics are inconsistent")


def _window_rows(window):
    a, b = read_rows(window / "scores-0.jsonl"), read_rows(window / "scores-1.jsonl")
    if set(a) & set(b):
        raise ValueError("Window shards overlap")
    return a | b


def prepare(args):
    pages, queries, text, visual, previous = load_inputs(args.source)
    old_protocol = read(args.window / "protocol.json")
    for name in SOURCE_FILES:
        if digest(args.source / name) != old_protocol["source_sha256"][name]:
            raise ValueError(f"Frozen source mismatch: {name}")
    if digest(args.qwen / "model.safetensors") != old_protocol["model_weight_sha256"]:
        raise ValueError("Qwen checkpoint hash mismatch")
    if digest(args.window / "image-sha256.json") != old_protocol["image_manifest_sha256"]:
        raise ValueError("Image manifest hash mismatch")
    old = _window_rows(args.window)
    if set(old) != set(queries):
        raise ValueError("NF4 window score coverage mismatch")
    chosen = sample_questions(queries)
    page_map = {p["id"]: p for p in pages}
    image_hashes = read(args.window / "image-sha256.json")
    plan = []
    for qid in chosen:
        query = queries[qid]["query"]  # Never read gold labels in any phase.
        candidates = build_candidates(pages, text[qid], visual[qid], previous[qid])
        old_scores = old[qid]["scores"]
        if len(old_scores) != 40 or [r["id"] for r in candidates] != [r["id"] for r in old_scores]:
            raise ValueError("Old window candidates do not match")
        entries = []
        for index, (candidate, saved) in enumerate(zip(candidates, old_scores, strict=True), 1):
            page = page_map[candidate["id"]]
            content = document_content(candidate, page)
            text_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if saved["rrf_rank"] != index or saved["input_text_sha256"] != text_hash:
                raise ValueError("Saved NF4 text hash or rank mismatch")
            score = float(saved["score"])
            if not math.isfinite(score):
                raise ValueError("Saved NF4 score is not finite")
            entries.append(
                {
                    "id": candidate["id"],
                    "corpus_id": page["corpus_id"],
                    "image_sha256": image_hashes[str(page["corpus_id"])],
                    "text": content,
                    "text_sha256": text_hash,
                    "nf4_score": score,
                }
            )
        plan.append(
            {
                "query_id": qid,
                "query": query,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "candidates": entries,
            }
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "plan.json", plan)
    protocol = {
        "purpose": "exploratory BF16 vs NF4 same-candidate precision diagnostic",
        "question_selection": "48 smallest SHA256(salt:query_id); independent of labels",
        "salt": SAMPLE_SALT,
        "questions": len(plan),
        "selected_question_ids": chosen,
        "selection_timing": "after overall results were inspected; not a clean held-out test",
        "source_files_sha256": {name: digest(args.source / name) for name in SOURCE_FILES},
        "window_files_sha256": {
            name: digest(args.window / name)
            for name in ("protocol.json", "image-sha256.json", "scores-0.jsonl", "scores-1.jsonl")
        },
        "model_weight_sha256": old_protocol["model_weight_sha256"],
        "model_config_sha256": {name: digest(args.qwen / name) for name in MODEL_CONFIGS},
        "plan_sha256": digest(args.output / "plan.json"),
        "script_sha256": digest(Path(__file__)),
        "dependency_sha256": dependency_hashes(),
        "runtime_versions": runtime_versions(),
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "bf16": {"weight": "original bf16 checkpoint", "compute_dtype": "bfloat16"},
        "nf4": {
            "weight": "same checkpoint quantized at runtime",
            "compute_dtype": "bfloat16",
            "double_quant": True,
        },
        "shared": {
            "max_length": 8192,
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
            "batch_size": 1,
            "document_modality_order": ["image", "text"],
            "warm_up": "original first source page as image then text, query warm up",
            "inputs": "question + original page image + title and quote or page text",
        },
        "nf4_recheck": {"first_hashed_questions": 3, "pages_per_question": 2, "max_abs_error": NF4_ATOL},
        "limitations": [
            "two English textbooks",
            "48 questions after prior test-set exploration",
            "no label or answer evaluation",
            "different results may depend on hardware/library versions",
        ],
    }
    write(args.output / "protocol.json", protocol)
    print(f"Frozen {len(plan)} questions × 40 same-candidate inputs", flush=True)


def check(args):
    protocol = read(args.output / "protocol.json")
    if (
        digest(Path(__file__)) != protocol["script_sha256"]
        or digest(args.output / "plan.json") != protocol["plan_sha256"]
    ):
        raise ValueError("Frozen implementation or input plan changed")
    if hashlib.sha256(PROMPT.encode()).hexdigest() != protocol["prompt_sha256"]:
        raise ValueError("Prompt changed")
    if dependency_hashes() != protocol["dependency_sha256"]:
        raise ValueError("Dependent source code changed")
    if runtime_versions() != protocol["runtime_versions"]:
        raise ValueError("Runtime library or platform version changed")
    if digest(args.qwen / "model.safetensors") != protocol["model_weight_sha256"]:
        raise ValueError("Model weights changed")
    for name, expected in protocol["model_config_sha256"].items():
        if digest(args.qwen / name) != expected:
            raise ValueError(f"Model configuration changed: {name}")
    for name, expected in protocol["source_files_sha256"].items():
        if digest(args.source / name) != expected:
            raise ValueError(f"Source changed: {name}")
    for name, expected in protocol["window_files_sha256"].items():
        if digest(args.window / name) != expected:
            raise ValueError(f"NF4 window output changed: {name}")
    return protocol, read(args.output / "plan.json")


def open_document(args, item):
    from PIL import Image

    raw = (args.source / "page-images" / f"{item['corpus_id']}.img").read_bytes()
    if hashlib.sha256(raw).hexdigest() != item["image_sha256"]:
        raise ValueError("Page image hash mismatch")
    if hashlib.sha256(item["text"].encode()).hexdigest() != item["text_sha256"]:
        raise ValueError("Candidate text hash mismatch")
    with Image.open(BytesIO(raw)) as image:
        return {"image": image.convert("RGB"), "text": item["text"]}


def warm_up_document(args):
    """Reproduce the original scoring run's warm-up image and content order."""
    from PIL import Image

    page = read(args.source / "pages.json")[0]
    raw = (args.source / "page-images" / f"{page['corpus_id']}.img").read_bytes()
    hashes = read(args.window / "image-sha256.json")
    if hashlib.sha256(raw).hexdigest() != hashes[str(page["corpus_id"])]:
        raise ValueError("Warm-up image hash mismatch")
    with Image.open(BytesIO(raw)) as image:
        return {"image": image.convert("RGB"), "text": "warm up"}


def verify_nf4(args):
    import torch

    from research_agent.multimodal_reranker import QwenVLReranker

    _, plan = check(args)
    torch.set_num_threads(4)
    model = QwenVLReranker(str(args.qwen), device="cuda", batch_size=1, quantization="nf4")
    model.predict({"text": "warm up"}, [warm_up_document(args)])
    differences = []
    for query in plan[:3]:
        for item in query["candidates"][:2]:
            doc = open_document(args, item)
            value = float(model.predict({"text": query["query"]}, [doc])[0])
            differences.append(
                {
                    "query_id": query["query_id"],
                    "id": item["id"],
                    "old": item["nf4_score"],
                    "new": value,
                    "absolute_difference": abs(value - item["nf4_score"]),
                }
            )
    maxdiff = max(x["absolute_difference"] for x in differences)
    if not math.isfinite(maxdiff) or maxdiff > NF4_ATOL:
        raise ValueError(f"NF4 reproducibility check failed: max diff {maxdiff} > {NF4_ATOL}")
    result = {
        "status": "passed",
        "samples": differences,
        "max_abs_difference": maxdiff,
        "protocol_sha256": digest(args.output / "protocol.json"),
        "model": model.identity,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "cuda_runtime": torch.version.cuda,
    }
    target = args.output / "nf4-repro.json"
    if target.exists():
        raise ValueError("NF4 repro output already exists")
    write(target, result)
    print(f"NF4 verified: {len(differences)} pairs, max difference {maxdiff}", flush=True)


def score(args):
    import torch
    from sentence_transformers import CrossEncoder

    _, plan = check(args)
    repro = read(args.output / "nf4-repro.json")
    if repro.get("status") != "passed" or repro.get("protocol_sha256") != digest(
        args.output / "protocol.json"
    ):
        raise ValueError("NF4 reproducibility must pass first")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 CUDA GPU required")
    torch.set_num_threads(4)
    model = CrossEncoder(
        str(args.qwen),
        device="cuda",
        local_files_only=True,
        trust_remote_code=False,
        max_length=8192,
        model_kwargs={"torch_dtype": torch.bfloat16, "use_safetensors": True},
        processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
    )
    if not model.supports("image"):
        raise ValueError("Model cannot handle images")
    model.eval()
    model.predict(
        [({"text": "warm up"}, warm_up_document(args))],
        prompt=PROMPT,
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    target = args.output / f"bf16-scores-{args.shard}.jsonl"
    assigned = [r for r in plan if r["query_id"] % args.shards == args.shard]
    finished = read_rows(target) if target.exists() else {}
    if not set(finished) <= {r["query_id"] for r in assigned}:
        raise ValueError("Invalid shard or resumed records")
    assigned_by_id = {r["query_id"]: r for r in assigned}
    for qid, row in finished.items():
        validate_saved(assigned_by_id[qid], row)
    hardware = {
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda_runtime": torch.version.cuda,
        "runtime_versions": runtime_versions(),
        "protocol_sha256": digest(args.output / "protocol.json"),
    }
    hardware_path = args.output / f"hardware-shard-{args.shard}.json"
    if hardware_path.exists() and read(hardware_path) != hardware:
        raise ValueError("GPU/runtime changed for resumed shard")
    if not hardware_path.exists():
        write(hardware_path, hardware)
    with target.open("a", encoding="utf-8") as stream:
        for query in assigned:
            if query["query_id"] in finished:
                continue
            scores = []
            for item in query["candidates"]:
                result = model.predict(
                    [({"text": query["query"]}, open_document(args, item))],
                    prompt=PROMPT,
                    batch_size=1,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                value = float(result[0])
                if not math.isfinite(value):
                    raise ValueError("Non-finite BF16 score")
                scores.append(value)
            ids = [{"id": item["id"]} for item in query["candidates"]]
            nf4 = [item["nf4_score"] for item in query["candidates"]]
            row = {
                "query_id": query["query_id"],
                "candidate_ids": [i["id"] for i in ids],
                "nf4_scores": nf4,
                "bf16_scores": scores,
                "ranking_nf4_20": sorted_by_qwen(ids, nf4),
                "ranking_bf16_20": sorted_by_qwen(ids, scores),
                "nf4_ties": score_statistics(nf4),
                "bf16_ties": score_statistics(scores),
            }
            validate_saved(query, row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            finished[query["query_id"]] = row
            print(f"BF16 shard {args.shard}: {len(finished)}/{len(assigned)}", flush=True)


def summarize(args):
    _, plan = check(args)
    rows = {}
    for shard in range(args.shards):
        part = read_rows(args.output / f"bf16-scores-{shard}.jsonl")
        if set(part) & set(rows):
            raise ValueError("Overlapping shards")
        rows.update(part)
    if set(rows) != {r["query_id"] for r in plan}:
        raise ValueError("Incomplete BF16 scores")
    for query in plan:
        validate_saved(query, rows[query["query_id"]])
    result = {"questions": len(rows), "note": "exploratory tie statistics, no qrels or answer evaluation"}
    for precision in ("nf4", "bf16"):
        stats = [r[f"{precision}_ties"] for r in rows.values()]
        result[precision] = {
            "mean_unique_scores": float(np.mean([r["unique_scores"] for r in stats])),
            "all_equal_questions": sum(r["all_equal"] for r in stats),
            "ties_crossing_rank20": sum(r["tie_crossing_rank20"] for r in stats),
        }
    result["mean_top20_overlap"] = float(
        np.mean([len(set(r["ranking_nf4_20"]) & set(r["ranking_bf16_20"])) / 20 for r in rows.values()])
    )
    write(args.output / "tie-summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify-nf4", "score", "summarize"))
    for name in ("source", "window", "output", "qwen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    {"prepare": prepare, "verify-nf4": verify_nf4, "score": score, "summarize": summarize}[args.phase](args)


if __name__ == "__main__":
    main()
