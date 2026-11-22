"""Shared DDP/QLoRA training primitives with explicit replica checks."""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import nullcontext

from research_agent.learning.spiqa_model import preprocess_pair


def trainable_digest(model) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    for name, parameter in sorted(model.named_parameters()):
        if not parameter.requires_grad:
            continue
        count += parameter.numel()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    if not count:
        raise ValueError("没有可训练的 LoRA 参数")
    return digest.hexdigest(), count


def assert_trainable_synced(model) -> tuple[str, int]:
    import torch.distributed as dist

    local = trainable_digest(model)
    if dist.is_initialized():
        values = [None] * dist.get_world_size()
        dist.all_gather_object(values, local)
        if any(value != values[0] for value in values[1:]):
            raise RuntimeError("LoRA 参数在多卡之间不一致，停止实验")
    return local


def train_epoch(
    wrapped, model, examples, sampler, optimizer, device: str, *, accumulation: int, grad_clip: float
):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as functional

    from research_agent.learning.spiqa_model import load_document

    indices = list(sampler)
    if not indices or len(indices) % accumulation:
        raise ValueError("每卡训练样本数须整除梯度累积步数")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum, updates = 0.0, 0
    started = time.perf_counter()
    for step, index in enumerate(indices):
        item = examples[index]
        document = load_document(item["root"], item["candidate"], "both")
        features = preprocess_pair(model, item["question"], document, device)
        should_step = (step + 1) % accumulation == 0
        context = wrapped.no_sync() if hasattr(wrapped, "no_sync") and not should_step else nullcontext()
        with context:
            prediction = wrapped(features)["scores"].float().view(-1)
            target = torch.tensor([item["label"]], dtype=torch.float32, device=device)
            loss = functional.binary_cross_entropy_with_logits(prediction, target)
            if not math.isfinite(loss.item()):
                raise ValueError("训练损失不是有限数")
            (loss / accumulation).backward()
        loss_sum += float(loss.detach().cpu())
        if should_step:
            named_trainable = [
                (name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad
            ]
            missing = [name for name, parameter in named_trainable if parameter.grad is None]
            if missing:
                raise RuntimeError(f"LoRA 参数缺少梯度，不能安全执行多卡同步：{missing[0]}")
            trainable = [parameter for _, parameter in named_trainable]
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if (not dist.is_initialized() or dist.get_rank() == 0) and (updates == 1 or updates % 20 == 0):
                print(
                    json.dumps(
                        {
                            "training_updates": updates,
                            "total_updates": len(indices) // accumulation,
                            "mean_loss_so_far": loss_sum / (step + 1),
                            "seconds": round(time.perf_counter() - started, 1),
                        }
                    ),
                    flush=True,
                )
    return {"examples": len(indices), "optimizer_steps": updates, "mean_loss": loss_sum / len(indices)}
