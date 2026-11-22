"""Exercise checkpoint save and reload without training or changing parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="仅验证 checkpoint 保存和加载，不训练")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    if args.scratch.exists():
        raise ValueError("检查目录已存在，不覆盖")
    import numpy as np
    import torch
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments, losses

    model = CrossEncoder(str(args.model), device="cpu", local_files_only=True, trust_remote_code=False)
    sample = Dataset.from_dict({"query": ["query"], "passage": ["candidate text"], "label": [1.0]})
    settings = CrossEncoderTrainingArguments(
        output_dir=str(args.scratch / "checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        save_only_model=True,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="qasper_paragraph_complete_rate",
        greater_is_better=True,
        use_cpu=True,
        report_to=[],
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=settings,
        train_dataset=sample,
        eval_dataset=sample,
        loss=losses.BinaryCrossEntropyLoss(model),
    )
    pairs = [["query", "candidate text"]]
    with torch.inference_mode():
        before = model.predict(pairs, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    checkpoint = args.scratch / "checkpoints" / "checkpoint-0"
    trainer.save_model(str(checkpoint))
    if not (checkpoint / "model.safetensors").is_file() or not (checkpoint / "tokenizer.json").is_file():
        raise RuntimeError("保存的模型缺少安全权重或 tokenizer")
    trainer.state.best_model_checkpoint = str(checkpoint)
    trainer._load_best_model()
    with torch.inference_mode():
        after = model.predict(pairs, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    if not np.allclose(before, after, rtol=0, atol=1e-7):
        raise RuntimeError("未训练模型在保存和重新加载后发生非预期变化")
    if any(param.grad is not None for param in model.model.parameters()):
        raise RuntimeError("只读 checkpoint 检查意外出现梯度")
    print(
        json.dumps(
            {
                "training_performed": False,
                "backward_performed": False,
                "optimizer_step_performed": False,
                "gradient_present": False,
                "small_model_checkpoint_save_load_passed": True,
                "big_model_training_or_optimizer_verified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
