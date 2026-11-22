"""Check actual training setup and one loss forward pass; never train or update weights."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from research_agent.learning.data import load_examples, split_examples
from research_agent.learning.trec_verified_full import document_split, text_identity, topic_split


def main() -> None:
    parser = argparse.ArgumentParser(description="只做数据、训练器和 GPU 前向检查；不训练")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments, losses

    if not torch.cuda.is_available():
        raise RuntimeError("检查需要可用的 CUDA 设备")
    parts = split_examples(load_examples(str(args.data)), seed=42)
    topics, texts = {}, {}
    for split, rows in parts.items():
        for row in rows:
            # query_id is the original TREC topic number, or a stable prefix containing it.
            topic = str(row.query_id).removeprefix("trec-covid-")
            if topic_split(topic) != split or document_split(text_identity(row.title, row.text)) != split:
                raise ValueError("题目或文档分组与预定划分不一致")
            topics.setdefault(topic, set()).add(split)
            texts.setdefault(text_identity(row.title, row.text), set()).add(split)
    if any(len(value) != 1 for value in (*topics.values(), *texts.values())):
        raise ValueError("不同划分之间出现题目或文档泄漏")
    train = parts["train"]
    negative = next(row for row in train if row.label == 0)
    positive = next(row for row in train if row.label > 0)
    sample = Dataset.from_dict(
        {
            "query": [negative.query, positive.query],
            "passage": [row.title + "\n" + row.text for row in (negative, positive)],
            "label": [0.0, 1.0],
        }
    )
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=512,
        device="cuda",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    config = CrossEncoderTrainingArguments(
        output_dir=str(args.scratch),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        save_safetensors=True,
        logging_strategy="epoch",
        report_to=[],
        seed=42,
        data_seed=42,
        use_cpu=False,
        dataloader_num_workers=0,
        load_best_model_at_end=False,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=config,
        train_dataset=sample,
        eval_dataset=sample,
        loss=losses.BinaryCrossEntropyLoss(model),
    )
    batch = trainer.data_collator([sample[0], sample[1]])
    batch = {
        key: value.to("cuda") if isinstance(value, torch.Tensor) else value for key, value in batch.items()
    }
    model.eval()
    with torch.inference_mode():
        loss = float(trainer.compute_loss(model, batch).item())
    if not math.isfinite(loss) or any(parameter.grad is not None for parameter in model.model.parameters()):
        raise RuntimeError("前向损失无效或出现意外梯度")
    print(
        json.dumps(
            {
                "training_performed": False,
                "optimizer_step_performed": False,
                "gradient_present": False,
                "loss_forward_only": loss,
                "device": str(next(model.model.parameters()).device),
                "split_rows": {name: len(rows) for name, rows in parts.items()},
                "split_labels": {
                    name: dict(Counter(str(row.label) for row in rows)) for name, rows in parts.items()
                },
                "distinct_topics": len(topics),
                "distinct_documents": len(texts),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
