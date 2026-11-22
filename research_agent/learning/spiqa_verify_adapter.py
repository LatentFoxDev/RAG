"""Reproduce an SPIQA validation pass after loading a saved LoRA adapter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .spiqa_compare import read_verified_rows
from .spiqa_metrics import measure, summarize
from .spiqa_study_data import sha256_file


def verify(training: Path, evaluation: Path, output: Path, *, tolerance: float = 1e-4) -> dict:
    report = json.loads((training / "training_report.json").read_text(encoding="utf-8"))
    training_protocol = json.loads((training / "protocol.json").read_text(encoding="utf-8"))
    protocol = json.loads((evaluation / "protocol.json").read_text(encoding="utf-8"))
    selected = Path(report["best_adapter"]).resolve(strict=True)
    epoch = report["best_trained_epoch"]
    if (
        protocol["split"] != "val"
        or protocol["modality"] != "both"
        or not protocol["quantized"]
        or protocol["input"] != training_protocol["input"]
        or report["input"] != training_protocol["input"]
        or protocol["base_model"] != training_protocol["base_model"]
        or Path(protocol["adapter"]).resolve() != selected
        or protocol["adapter_sha256"] != sha256_file(selected / "adapter_model.safetensors")
    ):
        raise ValueError("验证模型不是训练时选出的量化 LoRA 适配器")
    # Epoch files contain results directly; the external evaluation has a protocol as well.
    earlier_path = training / f"validation-epoch{epoch}"
    before = [
        json.loads(line)
        for line in (earlier_path / "per-query.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    earlier_summary = json.loads((earlier_path / "summary.json").read_text(encoding="utf-8"))
    if any(earlier_summary[key] != value for key, value in summarize(before).items()):
        raise ValueError("训练期间保存的验证汇总与逐题结果不一致")
    after = read_verified_rows(evaluation)
    if [row["question_id"] for row in before] != [row["question_id"] for row in after]:
        raise ValueError("保存和重新加载的验证问题不一致")
    differences = []
    for first, second in zip(before, after, strict=True):
        source = {
            "question_id": first["question_id"],
            "paper_id": first["paper_id"],
            "reference": first["reference"],
            "candidates": [{"figure": name} for name in first["candidate_ids"]],
        }
        if (
            measure(source, first["scores"]) != first
            or first["paper_id"] != second["paper_id"]
            or first["candidate_ids"] != second["candidate_ids"]
            or first["ranking"] != second["ranking"]
            or first["reference"] != second["reference"]
        ):
            raise ValueError("适配器重新加载后的候选或排名不一致")
        differences.extend(abs(a - b) for a, b in zip(first["scores"], second["scores"], strict=True))
    maximum = max(differences, default=0.0)
    if not math.isfinite(maximum) or maximum > tolerance:
        raise ValueError("适配器重新加载后的逐候选分数未复现")
    result = {
        "status": "passed",
        "epoch": epoch,
        "questions": len(after),
        "candidates": len(differences),
        "maximum_absolute_score_difference": maximum,
        "tolerance": tolerance,
        "adapter_sha256": protocol["adapter_sha256"],
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "evaluation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.training, args.evaluation, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
