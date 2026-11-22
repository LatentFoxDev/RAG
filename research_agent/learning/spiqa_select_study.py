"""Freeze SPIQA adapter selection using validation only, before test evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .spiqa_metrics import measure, summarize
from .spiqa_study_data import sha256_file


def select(pilot: Path, expanded: Path, pilot_data: Path, expanded_data: Path, output: Path) -> dict:
    plans = [
        json.loads((root / "plan.json").read_text(encoding="utf-8")) for root in (pilot_data, expanded_data)
    ]
    manifests = [
        json.loads((root / "image_sha256.json").read_text(encoding="utf-8"))
        for root in (pilot_data, expanded_data)
    ]
    if plans[0]["val"] != plans[1]["val"] or plans[0]["test"] != plans[1]["test"]:
        raise ValueError("两组训练使用了不同的固定验证或测试候选")
    used = {
        item["image"] for split in ("val", "test") for row in plans[0][split] for item in row["candidates"]
    }
    if any(manifests[0][name] != manifests[1][name] for name in used):
        raise ValueError("两组验证或测试图片的哈希不一致")
    reports = [
        json.loads((root / "training_report.json").read_text(encoding="utf-8")) for root in (pilot, expanded)
    ]
    protocols = [
        json.loads((root / "protocol.json").read_text(encoding="utf-8")) for root in (pilot, expanded)
    ]
    ignore = {"input", "train_examples"}
    if {key: val for key, val in protocols[0].items() if key not in ignore} != {
        key: val for key, val in protocols[1].items() if key not in ignore
    }:
        raise ValueError("两组训练除了数据量以外的协议不一致")
    validation_runs = []
    for root, report in zip((pilot, expanded), reports, strict=True):
        best = max(report["history"], key=lambda item: (item["validation"]["ndcg_at_5"], -item["epoch"]))
        if best["epoch"] != report["best_trained_epoch"]:
            raise ValueError("训练报告选择的轮次不是最优验证轮次")
        validation_runs.append(
            [
                json.loads(line)
                for line in (root / "validation-epoch0/per-query.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
        )
        for row in validation_runs[-1]:
            source = {
                "question_id": row["question_id"],
                "paper_id": row["paper_id"],
                "reference": row["reference"],
                "candidates": [{"figure": name} for name in row["candidate_ids"]],
            }
            if measure(source, row["scores"]) != row:
                raise ValueError("训练前验证的逐题记录不一致")
        if summarize(validation_runs[-1])["ndcg_at_5"] != report["baseline_validation"]["ndcg_at_5"]:
            raise ValueError("训练前验证汇总不一致")
        trained_path = root / f"validation-epoch{best['epoch']}" / "per-query.jsonl"
        trained = [json.loads(line) for line in trained_path.read_text(encoding="utf-8").splitlines() if line]
        if summarize(trained)["ndcg_at_5"] != best["validation"]["ndcg_at_5"] or len(trained) != len(
            validation_runs[-1]
        ):
            raise ValueError("训练后验证汇总不一致")
        for before, after in zip(validation_runs[-1], trained, strict=True):
            if any(
                before[key] != after[key] for key in ("question_id", "paper_id", "candidate_ids", "reference")
            ):
                raise ValueError("训练前后验证候选不一致")
            source = {
                "question_id": after["question_id"],
                "paper_id": after["paper_id"],
                "reference": after["reference"],
                "candidates": [{"figure": name} for name in after["candidate_ids"]],
            }
            if measure(source, after["scores"]) != after:
                raise ValueError("训练后验证逐题排名不一致")
    for left, right in zip(*validation_runs, strict=True):
        if (
            left["question_id"] != right["question_id"]
            or left["candidate_ids"] != right["candidate_ids"]
            or left["reference"] != right["reference"]
            or left["ranking"] != right["ranking"]
            or any(
                not math.isclose(a, b, abs_tol=1e-4)
                for a, b in zip(left["scores"], right["scores"], strict=True)
            )
        ):
            raise ValueError("两个实验的量化基线没有在同一验证集上复现")
    choices = [
        {
            "name": "pretrained_q4",
            "ndcg_at_5": reports[0]["baseline_validation"]["ndcg_at_5"],
            "adapter": None,
        }
    ]
    for name, report in zip(("pilot", "expanded"), reports, strict=True):
        best = next(item for item in report["history"] if item["epoch"] == report["best_trained_epoch"])
        adapter = Path(report["best_adapter"]).resolve(strict=True)
        choices.append(
            {
                "name": name,
                "ndcg_at_5": best["validation"]["ndcg_at_5"],
                "adapter": str(adapter),
                "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
                "epoch": best["epoch"],
            }
        )
    winner = max(choices, key=lambda item: item["ndcg_at_5"])
    result = {
        "scope": "validation only; frozen before any held-out SPIQA test scores",
        "selection_rule": "highest annotated validation NDCG@5; ties retain earlier choice",
        "choices": choices,
        "selected": winner,
        "limitation": "两种样本规模也改变训练步数，不是固定计算量的数据规模因果消融。",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "expanded", "pilot-data", "expanded-data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            select(args.pilot, args.expanded, args.pilot_data, args.expanded_data, args.output),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
