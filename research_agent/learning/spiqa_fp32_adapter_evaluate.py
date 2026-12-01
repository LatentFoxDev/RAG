"""Evaluate a saved FP32 LoRA on fixed SPIQA candidates using four GPUs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .spiqa_evaluate import evaluate, write_results
from .spiqa_fp32_adapter import load_fp32_adapter
from .spiqa_model import MAX_LENGTH, MAX_PIXELS, MIN_PIXELS
from .spiqa_qlora_study import model_versions, setup_study, write_json
from .spiqa_study_data import sha256_file


def run(args) -> None:
    import torch
    import torch.distributed as dist

    rank, world, local = setup_cuda()
    if world != 4:
        raise ValueError("固定对照使用四张 GPU")
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    barrier()
    rows, identity = setup_study(args, rank)
    torch.cuda.reset_peak_memory_stats(local)
    started = time.perf_counter()
    model = load_fp32_adapter(args.model, f"cuda:{local}", quantized=args.quantized, adapter=args.adapter)
    load_seconds = time.perf_counter() - started
    measured, summary = evaluate(
        model, rows[args.split], args.study, f"cuda:{local}", rank=rank, world=world, modality=args.modality
    )
    profiles = [None] * world
    dist.all_gather_object(
        profiles,
        {
            "rank": rank,
            "load_seconds": round(load_seconds, 3),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(local),
        },
    )
    if rank == 0:
        write_json(
            args.output / "protocol.json",
            {
                "input": identity,
                "split": args.split,
                "modality": args.modality,
                "base_model": str(args.model.resolve()),
                "quantized": args.quantized,
                "adapter": str(args.adapter.resolve()),
                "adapter_sha256": sha256_file(args.adapter / "adapter_model.safetensors"),
                "adapter_precision": "fp32",
                "max_length": MAX_LENGTH,
                "image_min_pixels": MIN_PIXELS,
                "image_max_pixels": MAX_PIXELS,
                "versions": model_versions(),
                "gpu_profiles": profiles,
            },
        )
        write_results(args.output / "results", measured, summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    barrier()
    shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "qasper", "model", "output", "adapter"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--modality", choices=("both", "image", "caption"), default="both")
    parser.add_argument("--quantized", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
