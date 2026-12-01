"""Check local multimodal scoring mechanics; synthetic inputs do not measure quality."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from PIL import Image

from research_agent.multimodal_reranker import QwenVLReranker


def main():
    parser = argparse.ArgumentParser(description="测试本地多模态重排模型的图片和文字输入")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quantization", choices=("none", "nf4"), default="none")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise SystemExit("输出文件已存在；请更换路径。")
    import torch

    if args.device.startswith("cuda"):
        # Initialize the selected GPU before resetting its allocator statistics.
        torch.cuda.set_device(torch.device(args.device))
        torch.cuda.reset_peak_memory_stats(args.device)
    model = QwenVLReranker(args.model_dir, args.device, batch_size=1, quantization=args.quantization)
    red, blue = Image.new("RGB", (128, 128), "red"), Image.new("RGB", (128, 128), "blue")
    started = perf_counter()
    text_scores = model.predict(
        {"text": "Find the page with a red figure."},
        [{"text": "A figure", "image": red}, {"text": "A figure", "image": blue}, {"text": "A red figure."}],
    )
    image_scores = model.predict({"image": red}, [{"image": blue}, {"image": red}])
    values = [*text_scores, *image_scores]
    if len(text_scores) != 3 or len(image_scores) != 2 or not all(math.isfinite(float(v)) for v in values):
        raise SystemExit("模型没有返回预期数量的有效分数。")
    report = {
        "model": model.identity,
        "device": args.device,
        "synthetic_test_only": True,
        "measures_ranking_quality": False,
        "text_query_scores": text_scores,
        "image_query_scores": image_scores,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(args.device)
        if args.device.startswith("cuda")
        else None,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
