"""Four-GPU BF16-base LoRA study on the frozen SPIQA candidate sets.

The frozen base model is loaded without quantization. Only the newly initialized
LoRA parameters are trainable; previously trained adapters are never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .spiqa_evaluate import evaluate, write_results
from .spiqa_model import MAX_LENGTH, MAX_PIXELS, MIN_PIXELS, load_model
from .spiqa_qlora_study import model_versions, setup_study, write_json
from .spiqa_training_core import assert_trainable_synced, train_epoch


def load_bf16_lora(model_dir: Path, device: str, *, adapter_dtype: str = "bf16"):
    import torch
    from peft import LoraConfig

    # This loader explicitly disables bitsandbytes and starts with a fresh base.
    model = load_model(model_dir, device, quantized=False, trainable=False)
    base = model[0].auto_model
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.add_adapter(
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none")
    )
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise ValueError("只有新建的 LoRA 参数可以训练")
    if adapter_dtype == "fp32":
        # Keep the small trainable adapters and their Adam states in FP32. The
        # frozen, unquantized backbone stays BF16; PEFT casts activations as needed.
        for _, parameter in trainable:
            parameter.data = parameter.data.to(torch.float32)
    elif adapter_dtype != "bf16":
        raise ValueError("LoRA 参数精度只支持 bf16 或 fp32")
    expected_dtype = torch.float32 if adapter_dtype == "fp32" else torch.bfloat16
    if any(parameter.dtype != expected_dtype for _, parameter in trainable):
        raise ValueError("LoRA 参数精度不一致")
    if any("bitsandbytes" in type(module).__module__ for module in model.modules()):
        raise ValueError("BF16 基座不允许包含 bitsandbytes 量化层")
    targets = [parameter for name, parameter in trainable if "lora_B" in name]
    if not targets or any(torch.count_nonzero(parameter).item() for parameter in targets):
        raise ValueError("新 LoRA 必须从零输出初始化")
    model.train()
    return model


def train(args) -> None:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DistributedSampler

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("本实验要求四张 GPU，以保持批次和既有对照一致")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    barrier()
    rows, identity = setup_study(args, rank)
    examples = []
    for row in rows["train"]:
        examples.extend(
            {
                "root": args.study,
                "question": row["question"],
                "candidate": candidate,
                "label": float(index == 0),
            }
            for index, candidate in enumerate(row["candidates"])
        )
    if not examples or len(examples) % (world * args.accumulation):
        raise ValueError("样本数不能整除四卡累积批量")
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(local)
    started = time.perf_counter()
    device = f"cuda:{local}"
    model = load_bf16_lora(args.model, device, adapter_dtype=args.adapter_dtype)
    wrapped = DistributedDataParallel(
        model, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False
    )
    previous, count = assert_trainable_synced(model)
    torch.manual_seed(args.seed + rank)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    sampler = DistributedSampler(examples, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    if rank == 0:
        dtypes = {}
        for name, parameter in model.named_parameters():
            group = "lora" if parameter.requires_grad else "frozen_base"
            key = f"{group}:{parameter.dtype}"
            dtypes[key] = dtypes.get(key, 0) + parameter.numel()
        write_json(
            args.output / "protocol.json",
            {
                "kind": "qwen3-vl-reranker-spiqa-bf16-base-lora",
                "input": identity,
                "base_model": str(args.model.resolve()),
                "quantized": False,
                "base_precision": "BF16",
                "adapter_precision": args.adapter_dtype.upper(),
                "gradient_checkpointing": "non-reentrant",
                "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
                "gpu_workers": world,
                "per_gpu_batch": 1,
                "gradient_accumulation": args.accumulation,
                "effective_global_batch": world * args.accumulation,
                "train_examples": len(examples),
                "trainable_parameters": count,
                "parameter_dtypes_and_counts": dtypes,
                "max_length": MAX_LENGTH,
                "image_min_pixels": MIN_PIXELS,
                "image_max_pixels": MAX_PIXELS,
                "checkpoint_selection": "highest validation annotated NDCG@5; ties prefer earlier epoch; baseline compared separately",
                "negative_labels": "same-paper non-reference figures are weak, incomplete relevance labels",
                "versions": model_versions(),
            },
        )
    val_rows, baseline = evaluate(
        model, rows["val"], args.study, device, rank=rank, world=world, modality="both"
    )
    if rank == 0:
        write_results(args.output / "validation-epoch0", val_rows, baseline)
        print(json.dumps({"epoch": 0, "validation": baseline}), flush=True)
    barrier()
    history = []
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        training = train_epoch(
            wrapped,
            model,
            examples,
            sampler,
            optimizer,
            device,
            accumulation=args.accumulation,
            grad_clip=1.0,
        )
        digest, _ = assert_trainable_synced(model)
        if digest == previous:
            raise RuntimeError("本轮 LoRA 参数没有更新")
        previous = digest
        all_training = [None] * world
        dist.all_gather_object(all_training, training)
        if rank == 0:
            checkpoint = args.output / f"adapter-epoch{epoch}"
            if checkpoint.exists():
                raise ValueError("拒绝覆盖 LoRA 检查点")
            model[0].auto_model.save_pretrained(str(checkpoint), safe_serialization=True)
            if not (checkpoint / "adapter_model.safetensors").is_file():
                raise ValueError("缺少 LoRA 安全权重")
        barrier()
        val_rows, val_summary = evaluate(
            model, rows["val"], args.study, device, rank=rank, world=world, modality="both"
        )
        entry = {"epoch": epoch, "train": all_training, "adapter_sha256": digest, "validation": val_summary}
        history.append(entry)
        if rank == 0:
            write_results(args.output / f"validation-epoch{epoch}", val_rows, val_summary)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        barrier()
    best = max(history, key=lambda item: (item["validation"]["ndcg_at_5"], -item["epoch"]))
    memories = [None] * world
    dist.all_gather_object(memories, torch.cuda.max_memory_allocated(local))
    if rank == 0:
        report = {
            "kind": "spiqa_bf16_lora_training",
            "input": identity,
            "baseline_validation": baseline,
            "history": history,
            "best_trained_epoch": best["epoch"],
            "best_adapter": str((args.output / f"adapter-epoch{best['epoch']}").resolve()),
            "bf16_baseline_preferred": best["validation"]["ndcg_at_5"] <= baseline["ndcg_at_5"],
            "peak_allocated_bytes_per_gpu": memories,
            "seconds": round(time.perf_counter() - started, 3),
        }
        write_json(args.output / "training_report.json", report)
        print(
            json.dumps(
                {
                    "best_trained_epoch": best["epoch"],
                    "best_adapter": report["best_adapter"],
                    "bf16_baseline_preferred": report["bf16_baseline_preferred"],
                }
            ),
            flush=True,
        )
    barrier()
    shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "qasper", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
    parser.add_argument("--accumulation", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adapter-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate 必须为有限正数")
    train(args)


if __name__ == "__main__":
    main()
