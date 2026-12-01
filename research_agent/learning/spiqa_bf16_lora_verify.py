"""Verify that a saved BF16 LoRA reproduces its training-time validation pass."""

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
        training_protocol["quantized"] is not False
        or protocol["quantized"] is not False
        or protocol["split"] != "val"
        or protocol["modality"] != "both"
        or protocol["input"] != training_protocol["input"]
        or report["input"] != training_protocol["input"]
        or protocol["base_model"] != training_protocol["base_model"]
        or Path(protocol["adapter"]).resolve() != selected
        or protocol["adapter_sha256"] != sha256_file(selected / "adapter_model.safetensors")
    ):
        raise ValueError("验证评估不是本轮 BF16 基座和选出的 LoRA 适配器")
    earlier = training / f"validation-epoch{epoch}"
    before = [
        json.loads(line)
        for line in (earlier / "per-query.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    summary = json.loads((earlier / "summary.json").read_text(encoding="utf-8"))
    if any(summary[key] != value for key, value in summarize(before).items()):
        raise ValueError("训练期间的验证汇总不一致")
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
        if measure(source, first["scores"]) != first or any(
            first[key] != second[key] for key in ("paper_id", "candidate_ids", "ranking", "reference")
        ):
            raise ValueError("保存与重载的验证候选或排名不一致")
        differences.extend(abs(a - b) for a, b in zip(first["scores"], second["scores"], strict=True))
    maximum = max(differences, default=0.0)
    if not math.isfinite(maximum) or maximum > tolerance:
        raise ValueError("适配器重载后的逐候选分数未复现")
    result = {
        "status": "passed",
        "epoch": epoch,
        "questions": len(after),
        "candidates": len(differences),
        "maximum_absolute_score_difference": maximum,
        "tolerance": tolerance,
        "adapter_sha256": protocol["adapter_sha256"],
        "precision": "bf16",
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
