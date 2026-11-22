"""Check the selected training checkpoint reproduces its development metric."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_rerank import fingerprint, read_json


def verify(training_report: Path, evaluation: Path) -> dict:
    training, protocol, summary = (
        read_json(training_report),
        read_json(evaluation / "protocol.json"),
        read_json(evaluation / "summary.json"),
    )
    if (
        protocol["partial_debug_only"]
        or summary["protocol_sha256"] != fingerprint(protocol)
        or summary["per_query_sha256"] != sha256_file(evaluation / "per-query.jsonl")
        or Path(protocol["model"]["path"]).resolve() != Path(training["best_trained_model"]).resolve()
    ):
        raise ValueError("重排评估不是训练所选模型的完整评估，或文件身份不一致")
    actual = summary["paragraph"]["methods"]["ce_top8"]["complete_rate"]
    expected = training["best_trained_qasper_complete_rate"]
    if summary["paragraph"]["eligible"] != training["baseline_qasper"]["eligible"] or not math.isclose(
        actual, expected, abs_tol=1e-12
    ):
        raise ValueError("重新加载的最佳模型与训练时验证指标不一致，停止后续对比")
    result = dict(
        status="passed",
        best_trained_epoch=training["best_trained_epoch"],
        qasper_complete_rate=actual,
        selected_for_use=training["selected_for_use"],
        selected_model=training["selected_model"],
    )
    output = evaluation / "epoch_verification.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="检查最佳训练 checkpoint 能否复现逐轮验证指标")
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.training_report, args.evaluation), ensure_ascii=False))


if __name__ == "__main__":
    main()
