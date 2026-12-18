"""训练小型 Qwen 在给定真实表格中选择原单元格，并绑定整行原文。"""

import argparse
import bisect
import hashlib
import json
import math
import random
import time
from pathlib import Path

from scripts.train_local_vlm import accelerate_gated_delta, dump, model_load, save_adapter


def load_table_examples(path, expected, *, training):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("已登记的表格数据指纹不同")
    data = json.loads(raw)
    if set(data) != {"tables", "cases"}:
        raise ValueError("表格输入字段不完整")
    tables = {}
    for sig, text in data["tables"].items():
        if hashlib.sha256(text.encode()).hexdigest() != sig:
            raise ValueError("原表文字发生变化")
        lines = text.splitlines()
        matrix = [line.split("\t") for line in lines]
        if len(matrix) < 2 or not all(len(row) == len(matrix[0]) for row in matrix):
            raise ValueError("表格行列不齐")
        tables[sig] = (lines, matrix)
    cases = data["cases"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("表格问句身份为空或重复")
    fields = {"id", "table", "question", "rows"} | ({"target"} if training else set())
    for q in cases:
        if set(q) != fields or not q["question"].strip() or q["rows"] != sorted(set(q["rows"])):
            raise ValueError("问题或可见行字段异常")
        lines, grid = tables[q["table"]]
        if not q["rows"] or not 1 <= q["rows"][0] <= q["rows"][-1] < len(lines):
            raise ValueError("可见行不在原表中")
        if training and q["target"] is not None:
            row, col = q["target"]
            if row not in q["rows"] or not 0 <= col < len(grid[0]) or not grid[row][col].strip():
                raise ValueError("监督坐标不在可见原表中")
    return tables, cases


def encode_cells(tokenizer, example, table, form):
    lines, grid = table
    header = grid[0]
    keep = example["rows"]
    lookup = "Question: " + example["question"] + "\nSupplied table:\n" + "\n".join(lines[i] for i in [0, *keep])
    prefix = lookup + "\nLocate a cell in these same supplied rows, or abstain.\n"
    parts = [prefix]
    length = len(prefix)
    bounds = []
    positions = []
    if form not in ("matrix", "labels"):
        raise ValueError("未知单元格表示")
    for i in keep:
        for j, value in enumerate(grid[i]):
            lead = ("[" + header[j] + "] " if form == "labels" else "") if value.strip() else ""
            start = length + len(lead)
            parts.extend((lead, value, "\t"))
            length = start + len(value) + 1
            if value.strip():
                bounds.append((start, start + len(value.rstrip())))
                positions.append((i, j))
        parts.append("\n")
        length += 1
    parts.append("Is a supported answer cell available?")
    seq = tokenizer("".join(parts), add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, _ in seq["offset_mapping"]]
    indices = []
    for left, right in bounds:
        last = bisect.bisect_left(starts, right) - 1
        if last < 0 or seq["offset_mapping"][last][1] <= left:
            raise ValueError("单元格没有对应的原始词元")
        indices.append(last)
    if (not indices or len(set(indices)) != len(indices) or len(seq["input_ids"]) > 8192
            or indices[-1] >= len(seq["input_ids"]) - 1):
        raise ValueError("单元格词元边界重复或超出可用上下文")
    return seq["input_ids"], [*indices, len(seq["input_ids"]) - 1], positions


def output_for(example, table, at, score):
    if at is None:
        return {"id": example["id"], "table": example["table"], "question": example["question"],
                "status": "insufficient", "coordinate": None, "margin": score}
    row, col = at
    lines, grid = table
    if row not in example["rows"] or not 0 <= col < len(grid[row]) or not grid[row][col].strip():
        raise ValueError("输出坐标无法回到给定原行")
    return {"id": example["id"], "table": example["table"], "question": example["question"],
            "status": "answerable", "coordinate": [row, col], "value": grid[row][col], "quote": lines[row], "margin": score}


def cell_scores(language, head, item, device):
    import torch

    ids, indices, _ = item
    tokens = torch.tensor([ids], device=device)
    hidden = language(input_ids=tokens, use_cache=False).last_hidden_state[0]
    return head(hidden.index_select(0, torch.tensor(indices, device=device)).float()).squeeze(-1)


def selection_loss(logits, positions, target, objective):
    logp = logits.log_softmax(0)
    if target is None:
        return -logp[-1]
    chosen = tuple(target)
    loss = -logp[positions.index(chosen)]
    if objective == "row-column":
        rows = [i for i, p in enumerate(positions) if p[0] == chosen[0]]
        cols = [i for i, p in enumerate(positions) if p[1] == chosen[1]]
        loss = loss - 0.15 * (logp[rows].logsumexp(0) + logp[cols].logsumexp(0))
    return loss


def main(args):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    plan = json.loads(args.plan.read_bytes())
    training = args.mode == "train"
    expected = plan["train_sha256"] if training else plan["eval_sha256"][args.fold]
    tables, cases = load_table_examples(args.data, expected, training=training)
    device = torch.device(args.device)
    if training and device.type != "cuda":
        raise ValueError("本训练需要显式分配显卡")
    if device.type == "cuda":
        accelerate_gated_delta(optional=not training)
    torch.manual_seed(plan["seed"])
    base = model_load(args.base, device)
    folder = args.parent if training else args.run / "adapter"
    model = PeftModel.from_pretrained(base, folder, is_trainable=training).eval()
    language = model.get_base_model().model.language_model
    head = torch.nn.Linear(base.config.text_config.hidden_size, 1, device=device)
    if training and args.head_checkpoint:
        head.load_state_dict(load_file(args.head_checkpoint), strict=True)
    total = sum(v.numel() for v in model.parameters()) + sum(v.numel() for v in head.parameters())
    if total > 1_000_000_000:
        raise ValueError("部署时加载的视觉、语言、适配器与选格层总量超过十亿")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    prepared = [encode_cells(tokenizer, c, tables[c["table"]], args.form) for c in cases]
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    manifest = {"form": args.form, "input_sha256": expected, "cases": len(cases), "tables": len(tables),
                "model_parameters": total, "head_parameters": sum(v.numel() for v in head.parameters()),
                "adapter_sha256": hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest(),
                "max_tokens": max(len(s[0]) for s in prepared), "seed": plan["seed"], "torch": torch.__version__}
    if training:
        params = [v for v in language.parameters() if v.requires_grad]
        if not params:
            raise ValueError("语言模型 LoRA 未启用")
        lr_lora, lr_head = plan.get("lora_lr", 1.5e-5), plan.get("head_lr", 0.00025)
        optimizer = torch.optim.AdamW([{"params": params, "lr": lr_lora},
                                      {"params": list(head.parameters()), "lr": lr_head}], weight_decay=0.01, fused=True)
        stride = 4
        total_steps = math.ceil(len(cases) / stride)
        warm = max(1, round(0.05 * total_steps))
        manifest.update(optimizer="AdamW", lora_lr=lr_lora, head_lr=lr_head, grad_accum=stride, objective=args.objective,
                        parent_head_sha256=hashlib.sha256(args.head_checkpoint.read_bytes()).hexdigest() if args.head_checkpoint else None,
                        total_steps=total_steps, warmup_steps=warm, minimum_lr_ratio=0.2)
        dump(args.out / "training-config.json", manifest)
        order = list(range(len(cases)))
        random.Random(plan["seed"]).shuffle(order)
        head.train()
        with (args.out / "progress.jsonl").open("x", encoding="utf-8") as log:
            for step, offset in enumerate(range(0, len(order), stride), 1):
                group = order[offset:offset+stride]
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for j in group:
                    c, item = cases[j], prepared[j]
                    logits = cell_scores(language, head, item, device)
                    loss = selection_loss(logits, item[2], c["target"], args.objective)
                    (loss / len(group)).backward()
                    loss_sum += float(loss.detach())
                if step == 1 and not any(p.grad is not None and torch.any(p.grad != 0) for p in params):
                    raise ValueError("真实训练未能更新 LoRA")
                factor = step / warm if step <= warm else 0.2 + 0.8 * 0.5 * (
                    1 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
                for g, lr in zip(optimizer.param_groups, (lr_lora, lr_head), strict=True):
                    g["lr"] = lr * factor
                norm = float(torch.nn.utils.clip_grad_norm_([*params, *head.parameters()], 1.0, error_if_nonfinite=True))
                optimizer.step()
                print(json.dumps({"step": step, "steps": total_steps, "loss": loss_sum / len(group), "grad_norm": norm,
                                  "seconds": round(time.monotonic()-start, 2)}), file=log, flush=True)
        save_adapter(model, args.out / "adapter")
        save_file({k:v.detach().contiguous().cpu() for k,v in head.state_dict().items()}, args.out / "cell-head.safetensors")
        dump(args.out / "completed.json", {"steps": total_steps, "seconds": round(time.monotonic()-start, 2)})
    else:
        trained = json.loads((args.run / "training-config.json").read_bytes())
        done = json.loads((args.run / "completed.json").read_bytes())
        averaged = (
            done.get("operation") == trained.get("operation") == "parameter_average"
            and done.get("adapter_sha256") == manifest["adapter_sha256"]
            and done.get("head_sha256") == hashlib.sha256((args.run / "cell-head.safetensors").read_bytes()).hexdigest()
        )
        if trained["form"] != args.form or trained["model_parameters"] != total or not (done.get("steps") or averaged):
            raise ValueError("单元格读取器与登记权重不同")
        headfile = args.run / "cell-head.safetensors"
        head.load_state_dict(load_file(headfile), strict=True)
        manifest["head_sha256"] = hashlib.sha256(headfile.read_bytes()).hexdigest()
        manifest["null_margin"] = 0.0
        dump(args.out / "run-config.json", manifest)
        head.eval()
        with torch.inference_mode(), (args.out / "predictions.jsonl").open("x", encoding="utf-8") as fp:
            for c, item in zip(cases, prepared, strict=True):
                scores = cell_scores(language, head, item, device)
                index = int(scores[:-1].argmax().item())
                margin = float(scores[index] - scores[-1])
                out = output_for(c, tables[c["table"]], item[2][index] if margin > 0 else None, margin)
                print(json.dumps(out, ensure_ascii=False), file=fp, flush=True)
        dump(args.out / "completed.json", {"rows":len(cases), "seconds":round(time.monotonic()-start, 2)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("train","predict"))
    for flag in ("base","data","plan","out"):
        cli.add_argument("--"+flag, required=True,type=Path)
    cli.add_argument("--parent", type=Path)
    cli.add_argument("--head-checkpoint", type=Path)
    cli.add_argument("--objective", choices=("cell","row-column"), default="cell")
    cli.add_argument("--run", type=Path)
    cli.add_argument("--fold", choices=("lookup","natural","lookup-present","lookup-withheld"))
    cli.add_argument("--form", choices=("matrix","labels"), required=True)
    cli.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parsed = cli.parse_args()
    if parsed.mode == "train" and parsed.parent is None or parsed.mode == "predict" and (parsed.run is None or not parsed.fold):
        cli.error("训练需要父适配器，推理需要冻结的检查点与评测划分")
    main(parsed)
