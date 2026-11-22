"""One training update and adapter round trip using a synthetic image and query."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

from research_agent.learning.spiqa_model import load_model, preprocess_pair


def adapter_digest(model):
    digest = hashlib.sha256()
    count = 0
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            count += parameter.numel()
            digest.update(name.encode())
            digest.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest(), count


def main():
    import torch
    import torch.nn.functional as functional

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("调试输出已存在，拒绝覆盖")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(torch.device(args.device))
    torch.cuda.reset_peak_memory_stats(torch.device(args.device))
    model = load_model(args.model_dir, args.device, quantized=True, trainable=True)
    before, count = adapter_digest(model)
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    document = {"text": "A test figure.", "image": Image.new("RGB", (96, 96), "red")}
    features = preprocess_pair(model, "Find the red figure.", document, args.device)
    outputs = model(features)
    loss = functional.binary_cross_entropy_with_logits(
        outputs["scores"].float().view(-1), torch.ones(1, device=args.device)
    )
    if not math.isfinite(loss.item()):
        raise ValueError("损失不是有限数")
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if (
        not gradients
        or not all(torch.isfinite(grad).all() for grad in gradients)
        or not any(torch.count_nonzero(grad).item() for grad in gradients)
    ):
        raise ValueError("LoRA 梯度缺失或无效")
    optim.step()
    after, _ = adapter_digest(model)
    if before == after:
        raise ValueError("训练后 LoRA 参数没有更新")
    adapter = args.output / "adapter"
    model[0].auto_model.save_pretrained(str(adapter), safe_serialization=True)
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("没有保存 LoRA 安全权重")
    model.eval()
    with torch.inference_mode():
        expected = float(
            model(preprocess_pair(model, "Find the red figure.", document, args.device))["scores"][0]
        )
    del optim, model
    torch.cuda.empty_cache()
    loaded = load_model(args.model_dir, args.device, quantized=True, adapter=adapter)
    with torch.inference_mode():
        actual = float(
            loaded(preprocess_pair(loaded, "Find the red figure.", document, args.device))["scores"][0]
        )
    if not math.isfinite(actual) or not math.isclose(expected, actual, abs_tol=0.001):
        raise ValueError("重新加载 LoRA 后的分数未复现")
    report = {
        "synthetic_fixture_only": True,
        "model_dir": str(args.model_dir.resolve()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(torch.device(args.device)),
        "trainable_parameters": count,
        "loss": loss.item(),
        "adapter_updated": before != after,
        "score_before_reload": expected,
        "score_after_reload": actual,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
