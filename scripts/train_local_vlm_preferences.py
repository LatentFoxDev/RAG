"""在同一个冻结起点和正例上比较监督训练与带参考模型的成对偏好损失。"""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from scripts.local_vlm_passages import PASSAGE_ID, PassageAnswer, expand_answer, make_input
from scripts.prepare_local_vlm_data import jsonl
from scripts.train_local_vlm import (
    Encoder,
    accelerate_gated_delta,
    compute_loss,
    dump,
    model_load,
    save_adapter,
)


def reject_tokens(encoder, row):
    pair = row["rejected_for_preference_training_only"]
    sources = row["payload"]["sources"]
    data, bindings = make_input(row["payload"], row["images"])
    if data != row["evidence_packet"]["input"] or pair == row["evidence_packet"]["target"]:
        raise ValueError("偏好对的上下文不同或选择项相同")
    expand_answer(PassageAnswer.model_validate(pair), sources, bindings)
    return encoder.target({**row, "evidence_packet": {**row["evidence_packet"], "target": pair}})


def dpo_term(chosen_logp, rejected_logp, reference_gap, beta):
    import torch.nn.functional as F

    return F.softplus(-beta * (chosen_logp - rejected_logp - reference_gap))


def fit(args):
    import torch
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("本训练需要已分配的 CUDA 显卡")
    device = torch.device("cuda")
    rows = jsonl(args.data)
    fingerprint = hashlib.sha256(args.data.read_bytes()).hexdigest()
    meta = json.loads((args.data.parent / "manifest.json").read_bytes())
    if meta["purpose"] != "train" or meta["format"] != PASSAGE_ID or meta["sample_sha256"] != fingerprint:
        raise ValueError("训练清单未通过冻结指纹校验")
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("偏好数据为空或编号重复")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    accelerate_gated_delta()
    base = model_load(args.base, device)
    count = sum(p.numel() for p in base.parameters())
    if count > 1_000_000_000:
        raise ValueError("生成底座超过十亿参数")
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    # 两个条件都关闭随机丢弃。eval() 仍允许后面的梯度更新。
    model.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    encoder = Encoder(args.base, 262144, prompt_profile=PASSAGE_ID, image_position="first")
    dump(
        args.out / "training-config.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "data_sha256": fingerprint,
            "initialized_adapter_sha256": hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            "base_stored_parameter_elements": count,
            "trainable_parameters": sum(p.numel() for p in trainable),
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "dropout_during_training": False,
        },
    )
    start = time.monotonic()
    prepared = {}
    with torch.inference_mode():
        for row in rows:
            inputs, _ = encoder.inputs(row, args.data.parent)
            yes, no = encoder.target(row), reject_tokens(encoder, row)
            if inputs["input_ids"].shape[1] + max(yes.numel(), no.numel()) > args.max_sequence:
                raise ValueError(f"{row['id']} 超出两组预定长度")
            chosen = -compute_loss(model, dict(inputs), yes, device) * yes.numel()
            rejected = -compute_loss(model, dict(inputs), no, device) * no.numel()
            prepared[row["id"]] = float(chosen - rejected)
    dump(args.out / "frozen-reference-gaps.json", prepared)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, fused=True)
    optimizer.zero_grad(set_to_none=True)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    steps = math.ceil(len(rows) / args.grad_accum)
    completed = 0
    with (args.out / "progress.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for lo in range(0, len(rows), args.grad_accum):
            batch = rows[lo : lo + args.grad_accum]
            avg_loss, avg_preference = 0.0, 0.0
            for row in batch:
                inputs, _ = encoder.inputs(row, args.data.parent)
                yes = encoder.target(row)
                loss = compute_loss(model, dict(inputs), yes, device)
                if args.preference_weight:
                    no = reject_tokens(encoder, row)
                    negative = compute_loss(model, dict(inputs), no, device)
                    extra = dpo_term(
                        -loss * yes.numel(), -negative * no.numel(), prepared[row["id"]], args.beta
                    )
                    avg_preference += float(extra.detach()) / len(batch)
                    loss = loss + args.preference_weight * extra
                if not torch.isfinite(loss):
                    raise ValueError("偏好训练损失非有限值")
                (loss / len(batch)).backward()
                avg_loss += float(loss.detach()) / len(batch)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            warm = max(1, min(5, steps // 10))
            scale = (
                min(1.0, (completed + 1) / warm)
                if completed < warm
                else max(0.20, 1 - (completed - warm) / max(1, steps - warm))
            )
            optimizer.param_groups[0]["lr"] = args.lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            completed += 1
            record = {
                "step": completed,
                "row": lo + len(batch),
                "rows": len(rows),
                "loss": round(avg_loss, 6),
                "preference_loss": round(avg_preference, 6),
                "grad_norm": float(norm),
                "lr": args.lr * scale,
                "skipped": 0,
                "seconds": round(time.monotonic() - start, 2),
            }
            print(json.dumps(record), file=log, flush=True)
            if completed == 1 or completed % 10 == 0:
                print(json.dumps(record), flush=True)
    save_adapter(model, args.out / "epoch-1")
    dump(
        args.out / "completed.json",
        {
            "rows_per_epoch": len(rows),
            "epochs": 1,
            "optimizer_steps": completed,
            "seconds": round(time.monotonic() - start, 2),
            "torch_peak_gpu_bytes": torch.cuda.max_memory_allocated(device),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "adapter", "data", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preference-weight", required=True, type=float, choices=(0.0, 0.5))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=3331)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-sequence", type=int, default=4608)
    args = parser.parse_args()
    if (
        not math.isfinite(args.beta)
        or args.beta <= 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or args.grad_accum < 1
    ):
        parser.error("训练超参数无效")
    fit(args)
