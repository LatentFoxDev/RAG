"""GPU smoke checks for epoch validation; never train, backpropagate, or step an optimizer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_agent.learning.cross_encoder_epoch_study import METRIC, make_evaluator
from research_agent.learning.data import load_examples, split_examples
from research_agent.learning.epoch_validation import QasperEvidenceValidator
from research_agent.learning.qasper_rerank import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="仅验证逐轮评测，不训练")
    for name in (
        "data",
        "model",
        "bundle",
        "dataset-dir",
        "reference",
        "tokenizer-json",
        "old-smoke",
        "scratch",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments, losses

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("本次检查要求恰好一张可见 GPU")
    if args.scratch.exists():
        raise ValueError("检查目录已存在，不覆盖")
    parts = split_examples(load_examples(args.data), seed=42)
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=512,
        device="cuda",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    validator = QasperEvidenceValidator(
        args.bundle, args.dataset_dir, args.reference, args.tokenizer_json, sample=8
    )
    qasper = validator.evaluate(model, batch_size=2)
    previous = read_json(args.old_smoke / "summary.json")
    prev_p = previous["paragraph"]["methods"]["ce_top8"]
    prev_h = previous["highlight"]["methods"]["ce_top8"]
    if (
        qasper["questions"] != previous["questions"]
        or qasper["paragraph_eligible"] != previous["paragraph"]["eligible"]
        or qasper["paragraph_complete_count"] != prev_p["complete_count"]
        or not math.isclose(
            qasper["paragraph_mean_fraction"], prev_p["mean_best_reference_fraction"], abs_tol=1e-12
        )
        or qasper["highlight_eligible"] != previous["highlight"]["eligible"]
        or qasper["highlight_complete_count"] != prev_h["complete_count"]
    ):
        raise ValueError("逐轮评估器与原固定候选评估的调试结果不一致")

    class EvaluatorFixture:
        def evaluate(self, received_model, batch_size):
            assert received_model is model and batch_size == 2
            return {
                **qasper,
                "partial_debug_only": False,
            }

    val = parts["val"]
    positive = next(row for row in val if row.label > 0)
    negative = next(row for row in val if row.label == 0 and row.query_id == positive.query_id)
    rows = [positive, negative]
    dataset = Dataset.from_dict(
        {
            "query": [row.query for row in rows],
            "passage": [row.title + "\n" + row.text for row in rows],
            "label": [float(row.label > 0) for row in rows],
        }
    )
    config = CrossEncoderTrainingArguments(
        output_dir=str(args.scratch),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        save_only_model=True,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="qasper_paragraph_complete_rate",
        greater_is_better=True,
        report_to=[],
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        eval_dataset=dataset,
        loss=losses.BinaryCrossEntropyLoss(model),
        evaluator=make_evaluator(EvaluatorFixture(), rows, batch_size=2),
    )
    # Trainer.evaluate runs its eval loop only. There is deliberately no trainer.train().
    metrics = trainer.evaluate()
    if METRIC not in metrics or not math.isclose(
        metrics[METRIC], qasper["paragraph_complete_rate"], abs_tol=1e-12
    ):
        raise ValueError("Trainer 的指标名称或数值没有正确传递")
    if any(parameter.grad is not None for parameter in model.model.parameters()):
        raise RuntimeError("只读评估意外产生梯度")
    print(
        json.dumps(
            {
                "training_performed": False,
                "backward_performed": False,
                "optimizer_step_performed": False,
                "gradient_present": False,
                "qasper_partial_debug_only": True,
                "qasper_debug_questions": qasper["questions"],
                "qasper_eligible": qasper["paragraph_eligible"],
                "qasper_metric_matches_existing_evaluation": True,
                "trainer_metric_key": METRIC,
                "trainer_evaluation_passed": True,
                "checkpoint_load_during_real_training_verified": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
