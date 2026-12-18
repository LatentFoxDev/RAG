"""载入论文抽取实验的 Qwen 和抽取层，在不含答案的真实段落上推理。"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from scripts.prepare_local_vlm_data import INSUFFICIENT, jsonl
from scripts.train_local_vlm import accelerate_gated_delta, dump, model_load
from scripts.train_local_vlm_extractive_reader import forward_scores, prediction, prepare


def validate_reader_input(row):
    required = {"id", "paper_id", "payload"}
    if set(row) not in (required, required | {"document_id"}) or set(row["payload"]) != {"question", "sources"}:
        raise ValueError("推理文件只能携带问题、论文和存储来源")
    identities = [row["id"], row["paper_id"], row.get("document_id", row["paper_id"]), row["payload"]["question"]]
    if not all(isinstance(s, str) and s.strip() for s in identities) or not isinstance(row["payload"]["sources"], list):
        raise ValueError("问题、文档标识或来源列表不完整")


def no_evidence(row):
    return {
        "id": row["id"], "paper_id": row["paper_id"], "question": row["payload"]["question"],
        "answer_margin": None, "candidate": None, "binding": None,
        "output": INSUFFICIENT, "served_output": INSUFFICIENT, "reason": "no_retrieved_passages",
    }


def main(args):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    start = time.monotonic()
    rows = jsonl(args.data)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("输入为空或题目重复")
    for row in rows:
        validate_reader_input(row)
    meta = json.loads((args.run / "training-config.json").read_bytes())
    finished = json.loads((args.run / "completed.json").read_bytes())
    if not finished["steps"]:
        raise ValueError("权重缺少已完成训练的记录")
    adapter = args.run / "adapter" if meta["arm"] == "joint" else args.parent_adapter
    if adapter is None:
        raise ValueError("只训练抽取层的条件需要原适配器")
    weights_sha = hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest()
    if meta["arm"] == "head" and weights_sha != meta["parent_adapter_sha256"]:
        raise ValueError("继承的原适配器与登记版本不同")
    device = torch.device(args.device)
    fast_kernel = device.type == "cuda" and accelerate_gated_delta(optional=True)
    language_only = getattr(args, "language_only_on_device", False)
    base = model_load(args.base, torch.device("cpu") if language_only else device, bf16=language_only)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    language = model.get_base_model().model.language_model
    head = torch.nn.Linear(base.config.text_config.hidden_size, 3, device=device).eval()
    head.load_state_dict(load_file(args.run / "span-head.safetensors"), strict=True)
    size = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
    if size != meta["parameters_with_adapter"] or size > 1_000_000_000:
        raise ValueError("推理权重参数量与训练登记不符")
    secondary = None
    span_occurrence = meta.get("occurrence", "single")
    reader_meta = {}
    if args.span_run:
        span_meta = json.loads((args.span_run / "training-config.json").read_bytes())
        span_done = json.loads((args.span_run / "completed.json").read_bytes())
        source_base = meta.get("base")
        direct_parent = (
            span_meta.get("parent_adapter_sha256") == weights_sha
            and span_meta.get("parent_head_sha256") == hashlib.sha256((args.run / "span-head.safetensors").read_bytes()).hexdigest()
        )
        same_base = direct_parent or (source_base is not None and span_meta.get("base") == source_base)
        span_occurrence = span_meta["occurrence"]
        if span_meta["arm"] != "joint" or not span_done["steps"] or not same_base:
            raise ValueError("区间适配器的底座、输入或训练记录不兼容")
        model.load_adapter(args.span_run / "adapter", adapter_name="span_reader", is_trainable=False)
        model.set_adapter("default")
        secondary = torch.nn.Linear(base.config.text_config.hidden_size, 3, device=device).eval()
        span_head = args.span_run / "span-head.safetensors"
        secondary.load_state_dict(load_file(span_head), strict=True)
        size = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in [*head.parameters(), *secondary.parameters()])
        if size > 1_000_000_000:
            raise ValueError("两套适配器共享底座后的总参数量超过十亿")
        reader_meta = {
            "span_occurrence": span_occurrence,
            "span_adapter_sha256": hashlib.sha256((args.span_run / "adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
            "span_head_sha256": hashlib.sha256(span_head.read_bytes()).hexdigest(),
        }
    if language_only:
        language.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=False)
    threshold = math.log(4) if args.policy == "odds4" else 0
    dump(args.out / "run-config.json", {
        "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "head_sha256": hashlib.sha256((args.run / "span-head.safetensors").read_bytes()).hexdigest(),
        "adapter_sha256": weights_sha, "parameters": size, "policy": args.policy,
        "margin": threshold, "occurrence": meta.get("occurrence", "single"), "device": str(device),
        "gated_delta_kernel": "fla" if fast_kernel else "torch",
        "weight_placement": "language_on_device_bf16" if language_only else "full_model", **reader_meta,
    })
    with torch.inference_mode(), (args.out / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            if row["payload"]["sources"]:
                data = prepare(row, tokenizer, meta.get("occurrence", "single"))
                source_scores, spans = forward_scores(language, head, data, tokenizer.pad_token_id, device)
                if secondary is not None:
                    model.set_adapter("span_reader")
                    if span_occurrence != meta.get("occurrence", "single"):
                        data = prepare(row, tokenizer, span_occurrence)
                    _, spans = forward_scores(language, secondary, data, tokenizer.pad_token_id, device)
                    model.set_adapter("default")
                pred = prediction(row, data, source_scores, spans)
                pred["served_output"] = pred["candidate"] if pred["answer_margin"] > threshold else INSUFFICIENT
            else:
                pred = no_evidence(row)
            print(json.dumps(pred, ensure_ascii=False), file=stream, flush=True)
    dump(args.out / "completed.json", {"rows": len(rows), "seconds": round(time.monotonic() - start, 2)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "run", "data", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--parent-adapter", type=Path)
    cli.add_argument("--span-run", type=Path, help="复用底座，另载一组训练完成的适配器及抽取层定位答案区间")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--language-only-on-device", action="store_true", help="完整底座以 BF16 加载，仅把文本输入所需的语言层和适配器移到指定设备")
    cli.add_argument("--policy", choices=("ordinary", "odds4"), required=True)
    main(cli.parse_args())
