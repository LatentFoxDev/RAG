"""Real four-GPU two-step smoke test of matched BCE or RankNet synchronization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.learning.distributed_study import (
    assert_replicas_synchronized,
    barrier,
    setup_cuda,
    shutdown,
)
from research_agent.learning.synchronized_ce_trainer import make_paired_trainer_class


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--objective", choices=("paired_bce", "ranknet"), required=True)
    args = parser.parse_args()
    rank, world, local = setup_cuda()
    if world != 4 or args.output.exists():
        raise ValueError("需要四卡及新的输出目录")
    barrier()
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainingArguments, losses
    from transformers import set_seed

    set_seed(42)
    model = CrossEncoder(
        str(args.model),
        num_labels=1,
        max_length=512,
        device=f"cuda:{local}",
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    initial = assert_replicas_synchronized(model)
    examples = [
        {
            "query": f"Which sample supports result {i}?",
            "positive": f"Result {i} is supported by data.",
            "negative": f"Unrelated material about item {i}.",
            "label": 1.0,
        }
        for i in range(8)
    ]
    settings = CrossEncoderTrainingArguments(
        output_dir=str(args.output / "trainer"),
        max_steps=2,
        per_device_train_batch_size=1,
        learning_rate=5e-6,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        report_to=[],
        seed=42,
        data_seed=42,
        use_cpu=False,
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        ddp_find_unused_parameters=False,
    )
    trainer = make_paired_trainer_class(args.objective)(
        model=model,
        args=settings,
        train_dataset=Dataset.from_list(examples),
        loss=losses.BinaryCrossEntropyLoss(model),
    )
    trainer.train()
    final = assert_replicas_synchronized(model)
    if initial == final:
        raise RuntimeError("训练后模型没有更新")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        report = {
            "status": "passed",
            "objective": args.objective,
            "gpu_workers": world,
            "optimizer_steps": trainer.state.global_step,
            "weights_updated": initial != final,
            "all_replicas_sha256": final,
            "synthetic_data_only": True,
        }
        with (args.output / "smoke-report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    barrier()
    shutdown()


if __name__ == "__main__":
    main()
