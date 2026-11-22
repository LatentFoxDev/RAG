"""Freeze a matched QASPER continuation choice on development data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qasper_hybrid_ce_study import sha256_file
from .qasper_rerank import fingerprint

NAMES = ("random_bce", "random_ranknet", "mixed_bce")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def select(baseline: Path, runs: Path, output: Path, mixed_manifest: Path | None = None) -> dict:
    if mixed_manifest is None:
        mixed_manifest = (
            Path(__file__).resolve().parents[2]
            / "artifacts/qasper-paired-negatives-20261102-v2/manifest.json"
        )
    protocol, summary = read(baseline / "protocol.json"), read(baseline / "summary.json")
    if (
        protocol["partial_debug_only"]
        or summary["protocol_sha256"] != fingerprint(protocol)
        or summary["per_query_sha256"] != sha256_file(baseline / "per-query.jsonl")
    ):
        raise ValueError("起始模型开发集基线不完整")
    base = summary["paragraph"]["methods"]["ce_top8"]
    choices = [
        {
            "name": "starting_model",
            "complete_rate": base["complete_rate"],
            "complete_count": base["complete_count"],
            "model": protocol["model"]["path"],
        }
    ]
    reports = []
    for name in NAMES:
        report = read(runs / f"train-{name}/training_report.json")
        verification = read(runs / f"eval-{name}/epoch_verification.json")
        if (
            verification["status"] != "passed"
            or report["initial_model"] != protocol["model"]
            or report["baseline_qasper"]["complete_rate"] != base["complete_rate"]
            or verification["best_trained_epoch"] != report["best_trained_epoch"]
            or verification["qasper_complete_rate"] != report["best_trained_qasper_complete_rate"]
        ):
            raise ValueError("某组模型身份或重新加载验证不一致")
        expected = "ranknet" if name == "random_ranknet" else "paired_bce"
        if report["objective"] != expected:
            raise ValueError("训练目标与预定组别不一致")
        reports.append(report)
        choices.append(
            {
                "name": name,
                "complete_rate": report["best_trained_qasper_complete_rate"],
                "best_epoch": report["best_trained_epoch"],
                "model": report["best_trained_model"],
            }
        )
    matching_keys = (
        "initial_model",
        "seed",
        "epochs",
        "gpu_workers",
        "queries_per_gpu_batch",
        "max_length",
        "eval_batch_size",
        "learning_rate",
        "train_queries",
        "optimizer_steps_per_epoch",
        "warmup_steps",
        "global_query_passage_pairs_per_batch",
        "splits",
    )
    if any(any(report[key] != reports[0][key] for key in matching_keys) for report in reports[1:]):
        raise ValueError("配对实验中非目标训练设置发生变化")
    if (
        reports[0]["data_sha256"] != reports[1]["data_sha256"]
        or reports[0]["data_sha256"] == reports[2]["data_sha256"]
    ):
        raise ValueError("实验组数据身份不符合随机和混合负例协议")
    manifest = read(mixed_manifest)
    counts = manifest["train_negative_counts"]
    if (
        manifest["random_sha256"] != reports[0]["data_sha256"]
        or manifest["mixed_sha256"] != reports[2]["data_sha256"]
        or manifest["train_queries"] != reports[0]["train_queries"]
        or counts.get("random") != counts.get("hard")
        or counts.get("random", 0) * 2 != manifest["train_queries"]
    ):
        raise ValueError("训练数据与冻结的混合负例清单不一致")
    selected = max(choices, key=lambda item: item["complete_rate"])
    result = {
        "scope": "QASPER dev; frozen before this round's holdout evaluations",
        "rule": "highest paragraph complete coverage; ties prefer earlier listed model including starting checkpoint",
        "choices": choices,
        "selected": selected,
        "mixed_manifest_sha256": sha256_file(mixed_manifest),
        "limitations": [
            "QASPER dev 已用于先前选参与研究，本次不是无偏估计。",
            "内部保留集在前一轮已查看，后续结果属于探索性复测。",
        ],
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "runs", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--mixed-manifest", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(select(args.baseline, args.runs, args.output, args.mixed_manifest), ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
