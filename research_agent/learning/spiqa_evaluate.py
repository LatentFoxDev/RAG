"""Evaluate the exact same frozen SPIQA candidates on multiple GPUs."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .spiqa_metrics import measure, summarize
from .spiqa_model import load_document, preprocess_pair


def evaluate(model, rows: list[dict], root: Path, device: str, *, rank: int, world: int, modality: str):
    import torch
    import torch.distributed as dist

    start = time.perf_counter()
    model.eval()
    local = []
    with torch.inference_mode():
        for index in range(rank, len(rows), world):
            row = rows[index]
            scores = []
            for candidate in row["candidates"]:
                # No reference label, answer, explanation or filename is passed to the model.
                document = load_document(root, candidate, modality)
                features = preprocess_pair(model, row["question"], document, device)
                score = model(features)["scores"].float().view(-1)
                if score.numel() != 1:
                    raise ValueError("重排模型对单个候选未返回一个分数")
                scores.append(float(score.item()))
            local.append(measure(row, scores))
    if dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
        combined = [item for group in gathered for item in group]
    else:
        combined = local
    by_id = {row["question_id"]: row for row in combined}
    if len(by_id) != len(combined) or set(by_id) != {row["question_id"] for row in rows}:
        raise ValueError("分布式评估缺题、重复题或多出题")
    ordered = [by_id[row["question_id"]] for row in rows]
    summary = summarize(ordered)
    summary["seconds"] = round(time.perf_counter() - start, 3)
    return ordered, summary


def write_results(output: Path, rows: list[dict], summary: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
