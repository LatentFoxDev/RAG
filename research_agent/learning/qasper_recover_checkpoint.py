"""Audit a saved QASPER checkpoint after a distributed trainer failed to exit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .qasper_hybrid_ce_study import model_identity, sha256_file
from .qasper_rerank import fingerprint, read_json


def verify(log: Path, baseline: Path, evaluation: Path, checkpoint: Path, output: Path) -> dict:
    """Require complete matching dev inputs and reproduction, without fabricating a training report."""
    text = log.read_text(encoding="utf-8", errors="replace")
    marker = "开始 QASPER 微调：hard"
    if text.count(marker) != 1:
        raise ValueError("找不到唯一的困难负例训练日志段")
    validations = []
    for line in text.split(marker, 1)[1].splitlines():
        begin = line.find('{"epoch_validation"')
        if begin >= 0:
            validations.append(json.JSONDecoder().raw_decode(line[begin:])[0])
    if len(validations) != 2 or {v["epoch_validation"] for v in validations} != {1.0, 2.0}:
        raise ValueError("日志缺少完整的两轮验证")
    best = max(validations, key=lambda row: (row["qasper_paragraph_complete_rate"], -row["epoch_validation"]))
    state = read_json(checkpoint / "trainer_state.json")
    if state["epoch"] != best["epoch_validation"] or state["global_step"] != best["steps"]:
        raise ValueError("检查点不是日志中验证最优的已训练轮次")
    base_protocol, base_summary = (read_json(baseline / name) for name in ("protocol.json", "summary.json"))
    protocol, summary = (read_json(evaluation / name) for name in ("protocol.json", "summary.json"))
    for directory, current_protocol, current_summary in (
        (baseline, base_protocol, base_summary),
        (evaluation, protocol, summary),
    ):
        if (
            current_protocol["partial_debug_only"]
            or current_protocol["selected_queries"] != current_protocol["total_queries"]
            or current_summary["questions"] != current_protocol["total_queries"]
            or current_summary["protocol_sha256"] != fingerprint(current_protocol)
            or current_summary["per_query_sha256"] != sha256_file(directory / "per-query.jsonl")
        ):
            raise ValueError("开发集结果不完整或数据身份校验失败")
    if {k: v for k, v in protocol.items() if k != "model"} != {
        k: v for k, v in base_protocol.items() if k != "model"
    } or protocol["model"] != model_identity(checkpoint):
        raise ValueError("检查点身份或固定开发集协议不一致")
    para = summary["paragraph"]
    actual = para["methods"]["ce_top8"]
    if (
        para["eligible"] != best["qasper_paragraph_eligible"]
        or actual["complete_count"] != best["qasper_paragraph_complete_count"]
        or not math.isclose(actual["complete_rate"], best["qasper_paragraph_complete_rate"], abs_tol=1e-12)
    ):
        raise ValueError("检查点独立加载后没有复现训练时验证结果")
    base_rate = base_summary["paragraph"]["methods"]["ce_top8"]["complete_rate"]
    result = {
        "status": "passed",
        "trainer_exit": "stalled_after_epoch2_manually_terminated",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_identity": protocol["model"],
        "best_trained_epoch": best["epoch_validation"],
        "dev_count": actual["complete_count"],
        "dev_eligible": para["eligible"],
        "dev_complete_rate": actual["complete_rate"],
        "pretrained_dev_complete_rate": base_rate,
        "selected_for_use": "fine_tuned" if actual["complete_rate"] > base_rate else "pretrained",
        "log_sha256": sha256_file(log),
        "evaluation_summary_sha256": sha256_file(evaluation / "summary.json"),
        "limitation": "仅恢复模型权重和验证指标；训练器没有正常退出，不声称完整优化器状态或完整训练报告。",
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "baseline", "evaluation", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.log, args.baseline, args.evaluation, args.checkpoint, args.output), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
