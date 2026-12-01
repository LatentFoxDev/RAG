"""User-launched epoch study; only validation controls checkpoint selection.

The caller is responsible for explicitly starting training. Importing this file,
building a trainer, and calling its evaluator do not train or update weights.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
from pathlib import Path

from research_agent.learning.data import dataset_digest, load_examples, split_examples, split_manifest
from research_agent.learning.distributed_study import (
    assert_replicas_synchronized,
    barrier,
    layout,
    setup_cuda,
    shutdown,
)
from research_agent.learning.epoch_validation import QasperEvidenceValidator, judged_pool_metrics
from research_agent.learning.qasper_hybrid_ce_study import model_identity, sha256_file
from research_agent.learning.qasper_rerank import fingerprint, read_json
from research_agent.learning.synchronized_ce_trainer import make_synchronized_trainer_class

METRIC = "eval_qasper_paragraph_complete_rate"


class ImprovementTracker:
    """Baseline-aware patience; equality keeps the earlier, less-trained model."""

    def __init__(self, baseline: float, patience: int):
        if not math.isfinite(baseline) or not 0 <= baseline <= 1 or type(patience) is not int or patience < 1:
            raise ValueError("基线或早停耐心值无效")
        self.best = baseline
        self.patience = patience
        self.non_improvements = 0

    def update(self, value: float) -> bool:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("验证指标必须是 0 到 1 之间的有限数")
        if value > self.best:
            self.best = value
            self.non_improvements = 0
        else:
            self.non_improvements += 1
        return self.non_improvements >= self.patience


def check_baseline(
    path: Path, validator: QasperEvidenceValidator, model_path: Path, batch_size: int, max_length: int
) -> dict:
    """Bind epoch 0 to the same full development set, pool, checkpoint and protocol."""
    protocol, result = read_json(path / "protocol.json"), read_json(path / "summary.json")
    expected_ids = fingerprint([q["query_id"] for q in validator.queries])
    if (
        validator.partial_debug_only
        or protocol["partial_debug_only"]
        or protocol["total_queries"] != validator.total_queries
        or protocol["selected_queries"] != validator.total_queries
        or result["questions"] != validator.total_queries
        or protocol["query_ids_sha256"] != expected_ids
        or protocol["dataset_sha256"] != validator.summary["dataset_sha256"]
        or protocol["bundle_summary_sha256"] != sha256_file(validator.bundle / "summary.json")
        or protocol["fixed_reference_files_sha256"] != validator.reference_digest
        or protocol["tokenizer"] != validator.tokenizer.identity
        or protocol["model"] != model_identity(model_path)
        or protocol["ce_max_length"] != max_length
        or protocol["batch_size"] != batch_size
        or protocol.get("workers", 1) != layout()[1]
        or protocol["ce_score"] != "raw_single_logit_identity_activation"
        or protocol["device"] != "cuda"
        or result["protocol_sha256"] != fingerprint(protocol)
        or result["per_query_sha256"] != sha256_file(path / "per-query.jsonl")
    ):
        raise ValueError("未微调基线不完整，或与训练验证的数据、候选、模型及参数不一致")
    paragraph = result["paragraph"]
    count, eligible = paragraph["methods"]["ce_top8"]["complete_count"], paragraph["eligible"]
    actual_eligible = sum(q["eligible_for_primary_summary"] for q in validator.queries)
    if eligible < 1 or eligible != actual_eligible or not 0 <= count <= eligible:
        raise ValueError("未微调基线的验证问题数或证据数量无效")
    rate = count / eligible
    if not math.isclose(rate, paragraph["methods"]["ce_top8"]["complete_rate"], abs_tol=1e-12):
        raise ValueError("未微调基线的证据覆盖率不一致")
    return dict(
        complete_count=count, eligible=eligible, complete_rate=rate, protocol_sha256=fingerprint(protocol)
    )


def make_evaluator(validator, val_rows, batch_size, validation_label="trec"):
    from sentence_transformers.evaluation import SentenceEvaluator

    class FixedDevelopmentEvaluator(SentenceEvaluator):
        def __init__(self):
            self.replica_checks = []

        def __call__(self, model, output_path=None, epoch=-1, steps=-1):
            fingerprint_sha = assert_replicas_synchronized(model)
            self.replica_checks.append(dict(epoch=epoch, steps=steps, state_sha256=fingerprint_sha))
            qasper = validator.evaluate(model, batch_size)
            if qasper["partial_debug_only"]:
                raise ValueError("调试样本不能作为正式训练的模型选择指标")
            pool = judged_pool_metrics(model, val_rows, batch_size, k=10)
            result = dict(
                qasper_paragraph_complete_rate=qasper["paragraph_complete_rate"],
                qasper_paragraph_complete_count=qasper["paragraph_complete_count"],
                qasper_paragraph_eligible=qasper["paragraph_eligible"],
                qasper_paragraph_mean_fraction=qasper["paragraph_mean_fraction"],
            )
            result.update(
                {
                    f"{validation_label}_judged_ndcg_at_10": pool["ndcg@10"],
                    f"{validation_label}_judged_mrr_at_10": pool["mrr@10"],
                    f"{validation_label}_judged_recall_at_10": pool["recall@10"],
                }
            )
            if qasper["highlight_complete_rate"] is not None:
                result["qasper_highlight_complete_rate"] = qasper["highlight_complete_rate"]
            if layout()[0] == 0:
                print(
                    json.dumps({"epoch_validation": epoch, "steps": steps, **result}, ensure_ascii=False),
                    flush=True,
                )
            return result

    return FixedDevelopmentEvaluator()


def make_early_stopping(baseline: float, patience: int):
    from transformers import TrainerCallback

    class BaselineAwareEarlyStopping(TrainerCallback):
        def __init__(self):
            self.tracker = ImprovementTracker(baseline, patience)

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not metrics or METRIC not in metrics:
                raise ValueError(f"验证缺少早停指标 {METRIC}")
            if self.tracker.update(float(metrics[METRIC])):
                control.should_training_stop = True
                if layout()[0] == 0:
                    print(f"早停：连续 {patience} 轮未超过现有最佳验证结果", flush=True)
            return control

    return BaselineAwareEarlyStopping()


def train(args):
    """Perform training only when this explicitly invoked CLI reaches trainer.train()."""
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8 or args.patience < 1:
        raise ValueError("训练轮数、批量、耐心值必须为正，最大长度至少为 8")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("学习率必须为有限正数")
    rank, world, local = setup_cuda()
    if args.output.exists():
        raise ValueError("输出目录已经存在，拒绝覆盖")
    if not args.model.is_dir():
        raise ValueError("只能使用已下载的本地预训练模型")
    barrier()
    data_hash = dataset_digest(args.data)
    parts = split_examples(load_examples(args.data), args.seed)
    if len({int(row.label > 0) for row in parts["train"]}) < 2 or not parts["val"]:
        raise ValueError("训练集必须包含正负例，验证集不能为空")
    if len(parts["train"]) % (args.batch_size * world):
        raise ValueError("训练样本数不能整除全局批量，拒绝静默丢弃样本")
    validator = QasperEvidenceValidator(args.bundle, args.dataset_dir, args.reference, args.tokenizer_json)
    baseline = check_baseline(args.baseline, validator, args.model, args.batch_size, args.max_length)

    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainingArguments, losses
    from transformers import set_seed

    set_seed(args.seed)
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=args.max_length,
        device=f"cuda:{local}",
        trust_remote_code=False,
        local_files_only=True,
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

    validation_label = getattr(args, "validation_label", "trec")
    if validation_label not in ("trec", "qasper_internal_weak"):
        raise ValueError("未知的训练数据内部验证集类型")
    baseline_pool = judged_pool_metrics(model, parts["val"], args.batch_size)
    settings = CrossEncoderTrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.epochs,
        save_only_model=True,
        save_safetensors=True,
        logging_strategy="epoch",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        use_cpu=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        load_best_model_at_end=True,
        metric_for_best_model="qasper_paragraph_complete_rate",
        greater_is_better=True,
    )
    stopper = make_early_stopping(baseline["complete_rate"], args.patience)
    trainer_class = make_synchronized_trainer_class()
    evaluator = make_evaluator(validator, parts["val"], args.batch_size, validation_label)
    trainer = trainer_class(
        model=model,
        args=settings,
        train_dataset=dataset(parts["train"]),
        eval_dataset=dataset(parts["val"]),
        loss=losses.BinaryCrossEntropyLoss(model),
        evaluator=evaluator,
        callbacks=[stopper],
    )
    trainer.train()
    if dataset_digest(args.data) != data_hash:
        raise ValueError("训练期间数据文件发生变化，结果不应使用")
    barrier()
    if rank != 0:
        barrier()
        shutdown()
        return None
    entries = [item for item in trainer.state.log_history if METRIC in item]
    if not entries or trainer.state.best_model_checkpoint is None or trainer.state.best_metric is None:
        raise RuntimeError("没有完整的逐轮验证与最佳 checkpoint")
    best_entry = max(entries, key=lambda item: item[METRIC])
    best_rate = float(best_entry[METRIC])
    if not math.isclose(best_rate, float(trainer.state.best_metric), abs_tol=1e-12):
        raise RuntimeError("最佳 checkpoint 与逐轮验证记录不一致")
    # load_best_model_at_end has restored the best trained checkpoint, not the last.
    best_trained_path = args.output / "model"
    model.save_pretrained(str(best_trained_path), safe_serialization=True)
    choose_finetuned = best_rate > baseline["complete_rate"]
    report = dict(
        kind="cross_encoder_epoch_study",
        seed=args.seed,
        max_epochs=args.epochs,
        completed_epochs=entries[-1]["epoch"],
        patience=args.patience,
        batch_size=args.batch_size,
        gpu_workers=world,
        effective_global_batch_size=args.batch_size * world,
        train_pairs=len(parts["train"]),
        optimizer_steps_per_full_epoch=len(parts["train"]) // (args.batch_size * world),
        dataloader_drop_last=True,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        data_sha256=data_hash,
        implementation_sha256={
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("distributed_study.py"),
                Path(__file__).with_name("epoch_validation.py"),
                Path(__file__).with_name("qasper_hybrid_ce_study.py"),
                Path(__file__).with_name("synchronized_ce_trainer.py"),
            )
        },
        splits=split_manifest(parts),
        baseline_qasper=baseline,
        **{f"baseline_{validation_label}_judged_pool": baseline_pool},
        selection_metric=METRIC,
        selection_rule="higher complete rate; tie prefers earlier checkpoint including epoch 0",
        best_trained_epoch=best_entry["epoch"],
        best_trained_qasper_complete_rate=best_rate,
        best_trained_checkpoint=trainer.state.best_model_checkpoint,
        best_trained_model=str(best_trained_path.resolve()),
        selected_for_use="fine_tuned" if choose_finetuned else "pretrained",
        selected_model=str(best_trained_path.resolve() if choose_finetuned else args.model.resolve()),
        validation_history=entries,
        replica_checks=evaluator.replica_checks,
        train_log=trainer.state.log_history,
        limitations=[
            "四卡每卡批量 2 时全局批量为 8，与此前单卡批量 2 的训练配置不同。",
            "QASPER dev 用于选模型，不能把开发集成绩作为未触碰测试集结论。",
            (
                "TREC 指标只在已标注的英文生物医学候选池上计算；验证集仅 10 个主题。"
                if validation_label == "trec"
                else "QASPER 训练数据内部候选池使用未标注的弱负例，不是完整人工相关性标签。"
            ),
            "仅保存模型权重，不支持完整优化器状态的可靠断点续训。",
            "未经训练或训练前向检查不保证正式反向传播不会显存不足。",
        ],
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "sentence-transformers", "datasets")
        },
    )
    (args.output / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    barrier()
    shutdown()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="用户主动启动的单机多 GPU 重排实验")
    for name in (
        "data",
        "model",
        "output",
        "bundle",
        "dataset-dir",
        "reference",
        "tokenizer-json",
        "baseline",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--validation-label", choices=("trec", "qasper_internal_weak"), default="trec")
    args = parser.parse_args()
    try:
        report = train(args)
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        parser.exit(2, f"重排训练失败：{exc}\n")
    if report is None:
        return
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("completed_epochs", "best_trained_epoch", "selected_for_use", "selected_model")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
