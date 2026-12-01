"""Four-GPU SPIQA QLoRA training and fixed-candidate multimodal evaluation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .spiqa_evaluate import evaluate, write_results
from .spiqa_model import MAX_LENGTH, MAX_PIXELS, MIN_PIXELS, load_model
from .spiqa_study_data import load_study, sha256_file
from .spiqa_training_core import assert_trainable_synced, train_epoch


def setup_study(args, rank):
    if rank == 0:
        _, verification = load_study(args.study, args.qasper, verify_images=True)
        print(json.dumps({"verified_input": verification}, ensure_ascii=False), flush=True)
    barrier()
    rows, identity = load_study(args.study, args.qasper, verify_images=False)
    return rows, identity


def model_versions() -> dict:
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "sentence-transformers", "peft", "bitsandbytes")
    }


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def train(args):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DistributedSampler

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("正式 SPIQA 微调要求四张 GPU；小模型调试请使用专门的 smoke 脚本")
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
    if len(examples) % (world * args.accumulation):
        raise ValueError("训练样本数不能整除四卡累积批量，拒绝静默丢弃或重复")
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(local)
    device = f"cuda:{local}"
    start = time.perf_counter()
    model = load_model(args.model, device, quantized=True, trainable=True)
    wrapped = DistributedDataParallel(
        model, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False
    )
    initial, trainable_parameters = assert_trainable_synced(model)
    torch.manual_seed(args.seed + rank)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    sampler = DistributedSampler(examples, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    if rank == 0:
        write_json(
            args.output / "protocol.json",
            {
                "kind": "qwen3-vl-reranker-spiqa-qlora",
                "input": identity,
                "base_model": str(args.model.resolve()),
                "quantization": "NF4 double quantization, BF16 compute",
                "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
                "gpu_workers": world,
                "per_gpu_batch": 1,
                "gradient_accumulation": args.accumulation,
                "effective_global_batch": world * args.accumulation,
                "train_examples": len(examples),
                "trainable_parameters": trainable_parameters,
                "max_length": MAX_LENGTH,
                "image_min_pixels": MIN_PIXELS,
                "image_max_pixels": MAX_PIXELS,
                "checkpoint_selection": "highest validation annotated NDCG@5; ties prefer earlier epoch; baseline compared separately",
                "negative_labels": "same-paper non-reference figures are weak, incomplete relevance labels",
                "versions": model_versions(),
            },
        )
    val_rows, val_summary = evaluate(
        model, rows["val"], args.study, device, rank=rank, world=world, modality="both"
    )
    baseline_summary = val_summary
    if rank == 0:
        write_results(args.output / "validation-epoch0", val_rows, val_summary)
        print(json.dumps({"epoch": 0, "validation": val_summary}), flush=True)
    barrier()
    history = []
    previous = initial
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
                raise ValueError("LoRA 检查点路径已经存在")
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
    memory = torch.cuda.max_memory_allocated(local)
    memories = [None] * world
    dist.all_gather_object(memories, memory)
    if rank == 0:
        report = {
            "kind": "spiqa_qlora_training",
            "input": identity,
            "baseline_validation": baseline_summary,
            "history": history,
            "best_trained_epoch": best["epoch"],
            "best_adapter": str((args.output / f"adapter-epoch{best['epoch']}").resolve()),
            "quantized_baseline_preferred": best["validation"]["ndcg_at_5"] <= baseline_summary["ndcg_at_5"],
            "peak_allocated_bytes_per_gpu": memories,
            "seconds": round(time.perf_counter() - start, 3),
        }
        write_json(args.output / "training_report.json", report)
        print(
            json.dumps(
                {
                    "best_trained_epoch": best["epoch"],
                    "best_adapter": report["best_adapter"],
                    "quantized_baseline_preferred": report["quantized_baseline_preferred"],
                }
            ),
            flush=True,
        )
    barrier()
    shutdown()


def run_evaluation(args):
    import torch
    import torch.distributed as dist

    rank, world, local = setup_cuda()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    barrier()
    rows, identity = setup_study(args, rank)
    if args.adapter and not args.adapter.is_dir():
        raise ValueError("指定的 LoRA 目录不存在")
    torch.cuda.reset_peak_memory_stats(local)
    started = time.perf_counter()
    device = f"cuda:{local}"
    model = load_model(args.model, device, quantized=args.quantized, adapter=args.adapter)
    load_seconds = time.perf_counter() - started
    measured, summary = evaluate(
        model, rows[args.split], args.study, device, rank=rank, world=world, modality=args.modality
    )
    local_profile = {
        "rank": rank,
        "load_seconds": round(load_seconds, 3),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(local),
    }
    profiles = [None] * world
    if dist.is_initialized():
        dist.all_gather_object(profiles, local_profile)
    else:
        profiles = [local_profile]
    if rank == 0:
        protocol = {
            "input": identity,
            "split": args.split,
            "modality": args.modality,
            "base_model": str(args.model.resolve()),
            "quantized": args.quantized,
            "adapter": str(args.adapter.resolve()) if args.adapter else None,
            "adapter_sha256": sha256_file(args.adapter / "adapter_model.safetensors")
            if args.adapter
            else None,
            "max_length": MAX_LENGTH,
            "image_min_pixels": MIN_PIXELS,
            "image_max_pixels": MAX_PIXELS,
            "versions": model_versions(),
            "gpu_profiles": profiles,
        }
        write_json(args.output / "protocol.json", protocol)
        write_results(args.output / "results", measured, summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    barrier()
    shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "evaluate"):
        part = sub.add_parser(name)
        for argument in ("study", "qasper", "model", "output"):
            part.add_argument(f"--{argument}", type=Path, required=True)
        if name == "train":
            part.add_argument("--epochs", type=int, choices=range(1, 4), default=2)
            part.add_argument("--accumulation", type=int, choices=range(1, 5), default=2)
            part.add_argument("--learning-rate", type=float, default=1e-4)
            part.add_argument("--seed", type=int, default=42)
        else:
            part.add_argument("--split", choices=("val", "test"), required=True)
            part.add_argument("--modality", choices=("both", "image", "caption"), default="both")
            part.add_argument("--quantized", action="store_true")
            part.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("learning-rate 必须为有限正数")
        train(args)
    else:
        run_evaluation(args)


if __name__ == "__main__":
    main()
