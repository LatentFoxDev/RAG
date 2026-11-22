"""Optional GPU fine-tuning. No model/download occurs until this CLI is invoked."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.data import (
    dataset_digest,
    load_examples,
    overlap_warnings,
    query_groups,
    split_examples,
    split_manifest,
)
from research_agent.learning.evaluate import evaluate, ranking_metrics
from research_agent.retrieval import feature_rows


def train_cross_encoder(
    data_path: str,
    output_dir: str,
    model_name: str,
    *,
    allow_download: bool = False,
    seed: int = 42,
    epochs: int = 1,
    batch_size: int = 8,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    device: str = "cpu",
    k: int = 10,
) -> dict:
    if not model_name.strip():
        raise ValueError("必须显式指定本地 backbone 路径或模型 ID")
    if epochs < 1 or batch_size < 1 or max_length < 8 or k < 1:
        raise ValueError("epochs、batch_size、k 必须为正，max_length 至少为 8")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate 必须是有限正数")
    output = Path(output_dir)
    if output.exists():
        raise ValueError("训练输出目录已存在，请指定新目录")
    if not allow_download and not Path(model_name).exists():
        raise ValueError("默认仅接受本地模型路径；下载需显式传入 --allow-download")
    dataset_hash = dataset_digest(data_path)
    parts = split_examples(load_examples(data_path), seed)
    if len({int(row.label > 0) for row in parts["train"]}) < 2:
        raise ValueError("CrossEncoder 二元训练集必须同时含 label=0 和 label>0")
    try:
        from datasets import Dataset
        from sentence_transformers import CrossEncoder
        from sentence_transformers.cross_encoder import (
            CrossEncoderTrainer,
            CrossEncoderTrainingArguments,
            losses,
        )
        from transformers import set_seed
    except ImportError as exc:
        raise ValueError("缺少可选训练依赖，请先安装项目的 [training] extra") from exc

    set_seed(seed)
    # Never execute a downloaded repository's custom Python. Require safe tensors.
    model = CrossEncoder(
        model_name,
        num_labels=1,
        max_length=max_length,
        device=device,
        trust_remote_code=False,
        local_files_only=not allow_download,
        model_kwargs={"use_safetensors": True},
    )

    def dataset(rows):
        return Dataset.from_dict(
            {
                "query": [row.query for row in rows],
                "passage": [row.title + "\n" + row.text for row in rows],
                "label": [float(row.label > 0) for row in rows],
            }
        )

    args = CrossEncoderTrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        save_safetensors=True,
        logging_strategy="epoch",
        report_to=[],
        seed=seed,
        data_seed=seed,
        use_cpu=device == "cpu",
        dataloader_num_workers=0,
        load_best_model_at_end=False,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=dataset(parts["train"]),
        eval_dataset=dataset(parts["val"]),
        loss=losses.BinaryCrossEntropyLoss(model),
    )
    trainer.train()
    model.save_pretrained(str(output / "model"), safe_serialization=True)

    def reranked_metrics(rows):
        measurements = []
        for group in query_groups(rows):
            baseline, _ = feature_rows(group[0].query, [row.chunk() for row in group])
            predictions = model.predict(
                [(row.query, row.title + "\n" + row.text) for row in group],
                batch_size=batch_size,
                show_progress_bar=False,
            )
            scores = [float(value) for value in predictions]
            if not all(math.isfinite(value) for value in scores):
                raise ValueError("CrossEncoder 输出了非有限分数")
            order = sorted(
                (i for i, score in enumerate(baseline) if score > 0), key=lambda i: (-scores[i], group[i].id)
            )
            measurements.append(ranking_metrics([row.label for row in group], order, k))
        return {
            "queries": len(measurements),
            **{key: sum(row[key] for row in measurements) / len(measurements) for key in measurements[0]},
        }

    if dataset_digest(data_path) != dataset_hash:
        raise ValueError("训练期间数据文件发生变化，请用固定数据快照重新运行")
    report = {
        "schema_version": 1,
        "kind": "cross_encoder_binary_finetune",
        "created_at": datetime.now(UTC).isoformat(),
        "backbone": model_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "max_length": max_length,
        "learning_rate": learning_rate,
        "device": device,
        "dataset_sha256": dataset_hash,
        "splits": split_manifest(parts),
        "metrics_scope": "labelled candidate pools with lexical eligibility; macro query metrics",
        "metrics": {
            name: {"bm25": evaluate(rows, k=k), "cross_encoder": reranked_metrics(rows)}
            for name, rows in parts.items()
        },
        "training_log": trainer.state.log_history,
        "warnings": overlap_warnings(parts)
        + [
            "训练损失使用二元标签：label>0 转为 1；排名评估保留原始 0 至 3 的等级。",
            "将 model/ 目录配置为 RESEARCH_CROSS_ENCODER_PATH 可启用本地推理；不能作为 JSON ranker 加载。",
            "GPU 运算可能非完全确定；固定 seed 不保证跨硬件逐位一致。",
        ],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("sentence-transformers", "transformers", "torch", "datasets")
        },
    }
    (output / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="显式可选的 CrossEncoder 训练；默认禁止模型下载")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True, help="本地模型路径；下载模型需加 --allow-download")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--k", type=int, default=10)
    options = vars(parser.parse_args())
    options["data_path"] = options.pop("data")
    options["output_dir"] = options.pop("output")
    options["model_name"] = options.pop("model")
    try:
        report = train_cross_encoder(**options)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"CrossEncoder 训练失败：{exc}\n")
    print(json.dumps(report["metrics"]["test"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
