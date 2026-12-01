"""Verify real distributed QLoRA backward and synchronized updates on a tiny fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from research_agent.learning.distributed_study import barrier, setup_cuda, shutdown
from research_agent.learning.spiqa_model import load_model
from research_agent.learning.spiqa_training_core import assert_trainable_synced, train_epoch


def main():
    import torch
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DistributedSampler

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank, world, local = setup_cuda()
    if world < 2:
        raise ValueError("多卡同步检查至少需要两张 GPU")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "images").mkdir()
        for index, color in enumerate(("red", "blue", "green", "yellow")):
            Image.new("RGB", (64, 64), color).save(args.output / f"images/{index}.png")
    barrier()
    examples = [
        {
            "root": args.output,
            "question": f"Find figure {index}",
            "label": float(index % 2),
            "candidate": {"caption": "fixture", "image": f"images/{index % 4}.png"},
        }
        for index in range(world * 4)
    ]
    torch.manual_seed(42)
    device = f"cuda:{local}"
    model = load_model(args.model_dir, device, quantized=True, trainable=True)
    wrapped = DistributedDataParallel(
        model, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False
    )
    before, count = assert_trainable_synced(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    sampler = DistributedSampler(examples, num_replicas=world, rank=rank, shuffle=True, seed=42)
    metrics = train_epoch(wrapped, model, examples, sampler, optimizer, device, accumulation=2, grad_clip=1.0)
    after, _ = assert_trainable_synced(model)
    if before == after:
        raise RuntimeError("多卡一步训练后适配器没有更新")
    if rank == 0:
        report = {
            "synthetic_fixture_only": True,
            "gpus": world,
            "adapter_updated": True,
            "replicas_identical": True,
            "trainable_parameters": count,
            "per_rank": metrics,
        }
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
    barrier()
    shutdown()


if __name__ == "__main__":
    main()
