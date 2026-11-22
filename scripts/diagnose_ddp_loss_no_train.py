"""Trace the installed CrossEncoder loss through DDP without backward or updates."""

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
from research_agent.learning.synchronized_ce_trainer import make_synchronized_trainer_class


def main() -> None:
    parser = argparse.ArgumentParser(description="只读诊断 DDP 损失调用路径，不训练")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments, losses
    from torch.nn.parallel import DistributedDataParallel

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("此诊断要求四个 GPU 进程")
    if args.scratch.exists():
        raise ValueError("诊断目录已存在，拒绝覆盖")
    barrier()
    torch.manual_seed(1000 + rank)
    fixture_model = torch.nn.Linear(4, 4).to(f"cuda:{local}")
    mismatch_detected = False
    try:
        assert_replicas_synchronized(fixture_model)
    except RuntimeError as exc:
        if "模型参数不一致" not in str(exc):
            raise
        mismatch_detected = True
    if not mismatch_detected:
        raise RuntimeError("故意不同的虚构模型未被同步检查发现")
    model = CrossEncoder(
        str(args.model), device=f"cuda:{local}", local_files_only=True, trust_remote_code=False
    )
    data = Dataset.from_dict(
        {"query": ["question", "question"], "passage": ["relevant", "irrelevant"], "label": [1.0, 0.0]}
    )
    config = CrossEncoderTrainingArguments(
        output_dir=str(args.scratch),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        dataloader_drop_last=True,
        report_to=[],
    )
    loss = losses.BinaryCrossEntropyLoss(model)
    trainer = CrossEncoderTrainer(model=model, args=config, train_dataset=data, eval_dataset=data, loss=loss)
    wrapped = trainer.accelerator.prepare_model(model)
    if not isinstance(wrapped, DistributedDataParallel):
        raise RuntimeError("训练器没有创建 DDP 包装")
    trainer.model_wrapped = wrapped
    synchronized_sha = assert_replicas_synchronized(model)
    seen = []
    handle = wrapped.register_forward_pre_hook(lambda *_: seen.append(True))
    batch = trainer.data_collator([data[0], data[1]])
    batch = {
        key: item.to(f"cuda:{local}") if isinstance(item, torch.Tensor) else item
        for key, item in batch.items()
    }
    with torch.inference_mode():
        value = trainer.compute_loss(wrapped, dict(batch))
    old_calls = len(seen)
    fixed_class = make_synchronized_trainer_class()
    with torch.inference_mode():
        fixed = fixed_class.compute_loss(trainer, wrapped, dict(batch))
    fixed_calls = len(seen) - old_calls
    handle.remove()
    local_values = torch.tensor(
        [
            int(trainer.loss.model is wrapped),
            old_calls,
            fixed_calls,
            int(any(p.grad is not None for p in model.parameters())),
        ],
        device=f"cuda:{local}",
    )
    dist.all_reduce(local_values)
    if rank == 0:
        print(
            json.dumps(
                {
                    "workers": world,
                    "loss_model_is_ddp_count": int(local_values[0].item()),
                    "old_ddp_forward_invocations": int(local_values[1].item()),
                    "fixed_ddp_forward_invocations": int(local_values[2].item()),
                    "models_with_gradients": int(local_values[3].item()),
                    "synthetic_mismatched_replicas_detected": mismatch_detected,
                    "identical_real_model_replicas_sha256": synchronized_sha,
                    "same_finite_bce_loss": bool(
                        torch.isfinite(value) and torch.isfinite(fixed) and torch.isclose(value, fixed)
                    ),
                    "training_performed": False,
                    "backward_performed": False,
                    "optimizer_step_performed": False,
                }
            ),
            flush=True,
        )
    barrier()
    shutdown()


if __name__ == "__main__":
    main()
