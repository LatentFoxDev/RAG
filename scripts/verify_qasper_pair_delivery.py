"""Verify saved paired continuation results without downloading weights or using a GPU."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from research_agent.learning.qasper_compare_checkpoints import compare as compare_development
from research_agent.learning.qasper_domain_compare import compare as compare_holdout
from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_pairwise_select import NAMES, select
from research_agent.learning.qasper_rerank import fingerprint
from research_agent.learning.qasper_scifact_eval import compare as compare_external
from research_agent.learning.qasper_scifact_eval import measure, summary

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/qasper-text-pair-results-20261102-v1"
PREVIOUS = ROOT / "artifacts/qasper-study-results-20261102-v1"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify() -> dict:
    runs = RESULTS / "runs-v1"
    manifest = read(RESULTS / "MANIFEST.json")
    for item in manifest["files"]:
        path = RESULTS / item["path"]
        if (
            not path.resolve().is_relative_to(RESULTS.resolve())
            or not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha256_file(path) != item["sha256"]
        ):
            raise ValueError(f"交付文件缺失或校验失败：{item['path']}")
    references = (
        ("scifact-transfer-v1", "qasper-scifact-reference-20261102-v1"),
        ("t2-chinese-transfer-v1", "qasper-t2-reference-20261102-v1"),
    )
    with TemporaryDirectory(prefix="research-agent-paired-audit-") as temporary:
        target = Path(temporary)
        choice = select(
            PREVIOUS / "qasper-domain-runs-v1/eval-random",
            runs,
            target / "selection.json",
            ROOT / "artifacts/qasper-paired-negatives-20261102-v2/manifest.json",
        )
        if choice != read(runs / "frozen-selection.json"):
            raise ValueError("开发集模型选择不能复现")
        for name in NAMES:
            evaluation = runs / f"eval-{name}"
            report = read(runs / f"train-{name}/training_report.json")
            protocol, metrics = read(evaluation / "protocol.json"), read(evaluation / "summary.json")
            rate = metrics["paragraph"]["methods"]["ce_top8"]["complete_rate"]
            if (
                protocol["partial_debug_only"]
                or metrics["protocol_sha256"] != fingerprint(protocol)
                or metrics["per_query_sha256"] != sha256_file(evaluation / "per-query.jsonl")
                or protocol["model"]["path"] != report["best_trained_model"]
                or not math.isclose(rate, report["best_trained_qasper_complete_rate"], abs_tol=1e-12)
            ):
                raise ValueError(f"{name} 的开发集结果身份或验证值不一致")
            holdout = RESULTS / "holdout-v1"
            previous = PREVIOUS / "qasper-domain-heldout-v1/eval-random"
            comparison = compare_holdout(previous, holdout / f"eval-{name}", target / f"holdout-{name}")
            recorded = read(holdout / f"compare-start-{name}/comparison.json")
            if comparison != recorded:
                raise ValueError(f"{name} 的内部保留集比较无法复现")
        for other in ("random_ranknet", "mixed_bce"):
            development = compare_development(
                runs / "eval-random_bce", runs / f"eval-{other}", target / f"development-{other}"
            )
            if development != read(runs / f"compare-random_bce-{other}/comparison.json"):
                raise ValueError(f"{other} 的开发集比较无法复现")
            holdout = RESULTS / "holdout-v1"
            comparison = compare_holdout(
                holdout / "eval-random_bce", holdout / f"eval-{other}", target / f"holdout-pair-{other}"
            )
            if comparison != read(holdout / f"compare-random_bce-{other}/comparison.json"):
                raise ValueError(f"{other} 的匹配组比较无法复现")
        matched = compare_development(
            runs / "eval-random_bce-epoch2", runs / "eval-mixed_bce", target / "development-matched-epoch2"
        )
        if matched != read(runs / "compare-random_bce-epoch2-mixed_bce/comparison.json"):
            raise ValueError("第二轮负例组开发集配对比较无法复现")
        training = read(runs / "train-random_bce/training_report.json")
        epoch2 = next(row for row in training["validation_history"] if row["epoch"] == 2)
        epoch2_metrics = read(runs / "eval-random_bce-epoch2/summary.json")
        if (
            epoch2_metrics["paragraph"]["methods"]["ce_top8"]["complete_count"]
            != epoch2["qasper_paragraph_complete_count"]
        ):
            raise ValueError("随机负例第 2 轮重新加载后的分数与训练记录不同")
        checked_queries = {}
        for folder, reference_name in references:
            directory = RESULTS / folder
            reference = RESULTS / "data" / reference_name
            source = reference / "candidates.jsonl"
            protocol = read(reference / "protocol.json")
            if sha256_file(source) != protocol["candidate_sha256"]:
                raise ValueError(f"{reference_name} 固定候选哈希不一致")
            for name in ("pretrained", "starting_model", *NAMES):
                evaluation = directory / f"eval-{name}"
                metrics = read(evaluation / "summary.json")
                rows_path = evaluation / "per-query.jsonl"
                rows = [
                    json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line
                ]
                if (
                    sha256_file(rows_path) != metrics["per_query_sha256"]
                    or metrics["reference_sha256"] != protocol["candidate_sha256"]
                    or summary(rows) != metrics["reranked"]
                    or len(rows) != protocol["queries"]
                    or any(measure(row, row["scores"]) != row for row in rows)
                ):
                    raise ValueError(f"{folder}/{name} 的逐题指标不一致")
                checked_queries[folder] = len(rows)
            for name in NAMES:
                comparison = compare_external(
                    directory / "eval-starting_model", directory / f"eval-{name}", target / f"{folder}-{name}"
                )
                if comparison != read(directory / f"compare-starting_model-{name}/comparison.json"):
                    raise ValueError(f"{folder}/{name} 的配对比较无法复现")
            for other in ("random_ranknet", "mixed_bce"):
                comparison = compare_external(
                    directory / "eval-random_bce",
                    directory / f"eval-{other}",
                    target / f"{folder}-pair-{other}",
                )
                if comparison != read(directory / f"compare-random_bce-{other}/comparison.json"):
                    raise ValueError(f"{folder}/{other} 的匹配组比较无法复现")
    return {
        "status": "passed",
        "manifest_files_verified": len(manifest["files"]),
        "matched_models": len(NAMES),
        "holdout_questions": comparison_holdout_questions(RESULTS / "holdout-v1/eval-random_bce"),
        "external_questions": checked_queries,
        "selected": choice["selected"]["name"],
        "note": "仅重新计算已保存的逐题统计及文件身份，不重新加载模型或重跑训练。",
    }


def comparison_holdout_questions(directory: Path) -> int:
    return int(read(directory / "summary.json")["questions"])


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False))
