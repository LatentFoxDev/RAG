"""Figure retrieval on paper-disjoint SciVQA validation or test material."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_agent.learning.vidore_multimodal_eval import rrf_ranking, sha256_file
from research_agent.multimodal import CANDIDATE_LIMIT
from research_agent.retrieval import LexicalSnapshot
from research_agent.visual_encoder import VisualEncoder, normalize_vectors


def run(dataset: Path, output: Path, model_dir: Path, device: str, split: str = "validation"):
    data = dataset / "data"
    paths = {name: next(data.glob(f"{name}_*.json")) for name in ("train", "validation", "test")}
    if split not in {"validation", "test"}:
        raise ValueError("仅支持验证集或测试集")
    archive = data / f"images_{split}.zip"
    splits = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    forbidden = {item["paper_id"] for name in splits if name != split for item in splits[name]}
    eligible = [item for item in splits[split] if item["paper_id"] not in forbidden]
    questions = [item for item in eligible if item["qa_pair_type"] != "unanswerable"]
    figures = {}
    for item in eligible:
        figure_id = item["figure_id"]
        if figure_id in figures and any(
            item[key] != figures[figure_id][key] for key in ("image_file", "paper_id", "caption")
        ):
            raise ValueError("同一图表存在不一致的来源或图注")
        figures[figure_id] = item
    if not questions or not figures:
        raise ValueError("没有符合条件的图表和问题")
    encoder = VisualEncoder(model_dir, device)
    protocol = {
        "dataset": "katebor/SciVQA",
        "dataset_revision": "7aa5cf20bf60e6c244b017d7e14d7b8f9100cda7",
        "sha256": {path.name: sha256_file(path) for path in [*paths.values(), archive]},
        "eval_split": split,
        "split": f"{split} papers absent from both other splits; unanswerable questions excluded",
        "question_input": "question text alone; answer options and answers are not used",
        "corpus": f"all eligible {split} figures with author captions; no target caption prepended to query",
        "label": "source figure is the only known positive; other relevant figures may be unjudged",
        "model": encoder.identity,
        "rrf_k": 60,
        "candidate_limit": CANDIDATE_LIMIT,
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    started = time.perf_counter()
    records, vectors, image_hashes = [], [], {}
    with zipfile.ZipFile(archive) as source:
        names = {
            Path(name).name: name
            for name in source.namelist()
            if not name.startswith("__MACOSX/") and not name.endswith("/")
        }
        for figure_id, item in sorted(figures.items()):
            name = item["image_file"]
            if name not in names:
                raise ValueError("图片缺失")
            image = source.read(names[name])
            image_hashes[figure_id] = hashlib.sha256(image).hexdigest()
            vectors.append(encoder.encode_images([image])[0])
            records.append(
                {
                    "id": figure_id,
                    "document_id": item["paper_id"],
                    "title": "",
                    "text": item["caption"],
                    "locator": figure_id,
                }
            )
    image_elapsed = time.perf_counter() - started
    matrix = normalize_vectors(vectors, len(records))
    np.savez_compressed(
        output / "figure-vectors.npz", ids=np.asarray([row["id"] for row in records]), vectors=matrix
    )
    (output / "image-sha256.json").write_text(
        json.dumps(image_hashes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    snapshot = LexicalSnapshot(records)
    text_vectors, truncated = [], []
    for offset in range(0, len(questions), 16):
        batch = questions[offset : offset + 16]
        result, flags = encoder.encode_texts([item["question"] for item in batch])
        text_vectors.extend(result)
        truncated.extend(flags)
    per_query = []
    started = time.perf_counter()
    for item, vector, flag in zip(questions, text_vectors, truncated, strict=True):
        scores, _ = snapshot.feature_rows(item["question"], records)
        lex_order = sorted(
            (i for i, value in enumerate(scores) if value > 0), key=lambda i: (-scores[i], records[i]["id"])
        )[:CANDIDATE_LIMIT]
        lexical = [records[i]["id"] for i in lex_order]
        sims = matrix @ vector
        visual_order = sorted(range(len(records)), key=lambda i: (-float(sims[i]), records[i]["id"]))
        visual = [records[i]["id"] for i in visual_order[:CANDIDATE_LIMIT]]
        rankings = {"caption_bm25": lexical, "visual": visual, "rrf": rrf_ranking([lexical, visual])}
        target = item["figure_id"]
        row = {
            "instance_id": item["instance_id"],
            "figure_id": target,
            "paper_id": item["paper_id"],
            "question": item["question"],
            "qa_pair_type": item["qa_pair_type"],
            "figure_type": item["figure_type"],
            "truncated": flag,
            "ranks": {
                method: rank.index(target) + 1 if target in rank else None
                for method, rank in rankings.items()
            },
            "top5": {method: rank[:5] for method, rank in rankings.items()},
        }
        per_query.append(row)
    groups = {
        "all": per_query,
        "visual_question": [item for item in per_query if item["qa_pair_type"].endswith(" visual")],
        "nonvisual_question": [item for item in per_query if item["qa_pair_type"].endswith(" non-visual")],
    }
    metrics = {}
    for group_name, rows in groups.items():
        metrics[group_name] = {"questions": len(rows)}
        for method in ("caption_bm25", "visual", "rrf"):
            for k in (1, 5, 10):
                metrics[group_name][f"{method}_hit@{k}"] = sum(
                    row["ranks"][method] is not None and row["ranks"][method] <= k for row in rows
                ) / len(rows)
    by_paper = defaultdict(list)
    for row in per_query:
        by_paper[row["paper_id"]].append(
            int(row["ranks"]["rrf"] is not None and row["ranks"]["rrf"] <= 5)
            - int(row["ranks"]["caption_bm25"] is not None and row["ranks"]["caption_bm25"] <= 5)
        )
    paper_deltas = np.asarray([np.mean(values) for values in by_paper.values()])
    bootstrap = (
        np.random.default_rng(20261101)
        .choice(paper_deltas, size=(2000, len(paper_deltas)), replace=True)
        .mean(axis=1)
    )
    summary = {
        "figures": len(figures),
        "papers": len(by_paper),
        "questions": len(per_query),
        "excluded_unanswerable": len(eligible) - len(questions),
        "excluded_papers_shared_with_other_splits": len(
            {item["paper_id"] for item in splits[split]} & forbidden
        ),
        "truncated_queries": sum(truncated),
        "metrics": metrics,
        "paired_rrf_minus_caption_hit@5_by_paper": {
            "mean": float(paper_deltas.mean()),
            "bootstrap_95_percentile": [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])],
        },
        "timing_seconds": {"index_images": image_elapsed, "rank_queries": time.perf_counter() - started},
        "gpu_peak_allocated_mb": (
            round(encoder.torch.cuda.max_memory_allocated() / 1024**2, 1)
            if encoder.device == "cuda"
            else None
        ),
    }
    (output / "per-query.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in per_query),
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    run(args.dataset, args.output, args.model_dir, args.device, args.split)


if __name__ == "__main__":
    main()
