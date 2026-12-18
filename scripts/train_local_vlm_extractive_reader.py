"""训练同一台小型 Qwen 在已给论文段落中选出处、起点、终点或拒答。"""

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

from research_agent.evidence import normalize
from scripts.local_vlm_passages import intervals
from scripts.prepare_local_vlm_data import INSUFFICIENT, jsonl, validate_answer
from scripts.train_local_vlm import accelerate_gated_delta, dump, model_load, save_adapter

MAX_SPAN_TOKENS = 80


def encode_source(tokenizer, question, text, occurrence="single"):
    prefix = f"Question: {question}\nPaper passage:\n"
    if occurrence == "characters":
        prefix += text + "\nSame passage for locating the exact answer:\n"
        ids = list(tokenizer(prefix, add_special_tokens=False)["input_ids"])
        offsets = [None] * len(ids)
        spellings = tokenizer(list(text), add_special_tokens=False)["input_ids"] if text else []
        for i, subwords in enumerate(spellings):
            if not subwords and not text[i].isspace():
                raise ValueError("原文字无法映射到模型输入")
            ids.extend(subwords)
            offsets.extend([None] * len(subwords))
            if subwords and not text[i].isspace():
                offsets[-1] = (i, i + 1)
        tail = tokenizer("\nDoes the passage contain a direct answer to the question?", add_special_tokens=False)["input_ids"]
        ids.extend(tail)
        offsets.extend([None] * len(tail))
        if len(ids) > 2048 or not any(offsets):
            raise ValueError("逐字副本无可选字符或超出登记的词元预算")
        return ids, offsets
    first = len(prefix)
    rendered = prefix + text
    if occurrence in ("first", "second"):
        rendered += "\nSame passage for locating the exact answer:\n"
        second = len(rendered)
        rendered += text
    elif occurrence != "single":
        raise ValueError("未知的可选原文位置")
    origin = second if occurrence == "second" else first
    rendered += "\nDoes the passage contain a direct answer to the question?"
    seq = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if len(seq["input_ids"]) > 2048:
        raise ValueError("已登记实验句段超过词元预算")
    offsets = []
    for left, right in seq["offset_mapping"]:
        left, right = max(0, left - origin), min(len(text), right - origin)
        offsets.append((left, right) if left < right and text[left:right].strip() else None)
    if not any(offsets):
        raise ValueError("证据中没有可选原文词元")
    return seq["input_ids"], offsets


def supervision(row, offsets):
    sources = row["payload"]["sources"]
    if row["target"]["status"] == "insufficient":
        if row["target"]["claims"]:
            raise ValueError("撤去证据的训练样本含有陈述")
        return len(sources), []
    claim, = row["target"]["claims"]
    ref, = claim["references"]
    n = next(i for i, s in enumerate(sources) if s["source_id"] == ref["source_id"])
    raw = sources[n]["text"]
    quote_start = raw.find(ref["quote"])
    if quote_start < 0:
        raise ValueError("监督引用偏离原始段落")
    pattern = r"\s+".join(map(re.escape, normalize(claim["text"]).split(" ")))
    candidates = []
    for occurrence in re.finditer(pattern, ref["quote"]):
        left, right = quote_start + occurrence.start(), quote_start + occurrence.end()
        positions = [i for i, span in enumerate(offsets[n]) if span and span[1] > left and span[0] < right]
        if positions and positions[-1] - positions[0] < MAX_SPAN_TOKENS:
            candidates.append((positions[0], positions[-1]))
    if not candidates:
        raise ValueError(f"{row['id']} 训练答案无法绑定到原文词元")
    return n, sorted(set(candidates))


def prepare(row, tokenizer, occurrence="single"):
    payload = row["payload"]
    sources = payload["sources"]
    if not sources or len({s["source_id"] for s in sources}) != len(sources):
        raise ValueError("段落标识缺失或重复")
    document = row.get("document_id", row["paper_id"])
    if not document or any(s["kind"] != "chunk" or s["document_id"] != document for s in sources):
        raise ValueError("正文对照只接受与本篇论文绑定的检索段")
    ids, offsets = zip(*(encode_source(tokenizer, payload["question"], s["text"], occurrence) for s in sources), strict=True)
    return ids, offsets


def bound_answer(sources, index, left, right):
    source = sources[index]
    original = source["text"]
    if not 0 <= left < right <= len(original):
        raise ValueError("预测的字符范围越过来源")
    left += len(original[left:right]) - len(original[left:right].lstrip())
    right = left + len(original[left:right].rstrip())
    selected = [(a, b) for a, b in intervals(original) if a < right and b > left]
    if not selected or left >= right:
        raise ValueError("找不到承载预测答案的原句")
    first, last = selected[0][0], selected[-1][1]
    answer = {
        "status": "answerable",
        "claims": [{"text": original[left:right],
                    "references": [{"source_id": source["source_id"], "quote": original[first:last]}]}],
    }
    if not validate_answer(answer, sources, []):
        raise ValueError("输出未通过项目的原文引用绑定检查")
    return answer, {"chunk_id": source["chunk_id"], "start": left, "end": right,
                    "quote_start": first, "quote_end": last,
                    "text_sha256": hashlib.sha256(original.encode()).hexdigest()}


def forward_scores(language, head, item, pad, device):
    import torch

    ids, offsets = item
    longest = max(map(len, ids))
    tokens = torch.tensor([v + [pad] * (longest - len(v)) for v in ids], device=device)
    positions = torch.arange(longest, device=device)[None]
    lengths = torch.tensor([len(v) for v in ids], device=device)
    mask = positions < lengths[:, None]
    visible = torch.tensor([[bool(v) for v in row] + [False] * (longest - len(row)) for row in offsets],
                           device=device)
    hidden = language(input_ids=tokens, attention_mask=mask.long(), use_cache=False).last_hidden_state
    scores = head(hidden.float())
    where = scores[torch.arange(len(ids), device=device), lengths - 1, 2]
    source = torch.cat((where, where.new_zeros(1)))
    spans = scores[:, :, :2].masked_fill(~visible[:, :, None], float("-inf"))
    return source, spans


def objective(source, spans, label):
    import torch

    index, locations = label
    loss = -source.log_softmax(0)[index]
    if locations:
        start, end = spans[index].log_softmax(0).unbind(1)
        choices = torch.stack([start[a] + end[b] for a, b in locations])
        loss = loss - 0.5 * choices.logsumexp(0)
    return loss


def prediction(row, item, source_scores, spans):
    import torch

    sources = row["payload"]["sources"]
    selected = int(source_scores[:-1].argmax().item())
    margin = float((source_scores[selected] - source_scores[-1]).item())
    start, end = spans[selected].unbind(1)
    steps = torch.arange(len(start), device=spans.device)
    distance = steps[None, :] - steps[:, None]
    joint = (start[:, None] + end[None, :]).masked_fill((distance < 0) | (distance >= MAX_SPAN_TOKENS), -torch.inf)
    a, b = divmod(int(joint.argmax().item()), len(start))
    offsets = item[1][selected]
    candidate, binding = bound_answer(sources, selected, offsets[a][0], offsets[b][1])
    return {
        "id": row["id"], "paper_id": row["paper_id"], "question": row["payload"]["question"],
        "answer_margin": margin, "candidate": candidate, "binding": binding,
        "output": candidate if margin > 0 else INSUFFICIENT,
    }


def verified_rows(path, split):
    meta = json.loads((path.parent / "manifest.json").read_bytes())
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if meta["split"] != split or meta["pair_sha256"] != fingerprint:
        raise ValueError("论文划分或存档指纹不一致")
    rows = jsonl(path)
    if len(rows) != meta["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("配对题的条数或编号不正确")
    return rows, fingerprint


def run(args):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    train, train_sha = verified_rows(args.train, "train")
    dev, dev_sha = verified_rows(args.dev, "dev")
    warm, warm_sha = verified_rows(args.warmup, "train") if args.warmup else ([], None)
    if {r["paper_id"] for r in [*train, *warm]} & {r["paper_id"] for r in dev}:
        raise ValueError("训练和开发论文重叠")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    accelerate_gated_delta()
    base = model_load(args.base, device)
    full_size = sum(p.numel() for p in base.parameters())
    both = args.arm == "joint"
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=both).eval()
    language = model.get_base_model().model.language_model
    head = torch.nn.Linear(base.config.text_config.hidden_size, 3, device=device)
    if args.head_checkpoint:
        head.load_state_dict(load_file(args.head_checkpoint), strict=True)
    head_size = sum(p.numel() for p in head.parameters())
    total = sum(p.numel() for p in model.parameters()) + head_size
    if total > 1_000_000_000:
        raise ValueError("带适配器的完整模型超过十亿参数")
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    phases = []
    for phase, rows, epochs in (("warmup", warm, 1), ("train", train, args.epochs)):
        if rows:
            examples = []
            for row in rows:
                inputs = prepare(row, tokenizer, args.occurrence)
                examples.append((inputs, supervision(row, inputs[1])))
            phases.extend((phase, examples) for _ in range(epochs))
    parameters = [p for p in language.parameters() if p.requires_grad]
    groups = [{"params": list(head.parameters()), "lr": 0.0007}]
    if both:
        if not parameters:
            raise ValueError("语言模型 LoRA 没有可训练参数")
        groups.append({"params": parameters, "lr": 0.00002})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
    meta = {
        "arm": args.arm, "occurrence": args.occurrence, "seed": args.seed, "epochs": args.epochs, "grad_accum": 8,
        "max_span_tokens": MAX_SPAN_TOKENS,
        "train_sha256": train_sha, "dev_sha256": dev_sha,
        "parent_adapter_sha256": hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "parent_adapter": str(args.adapter), "base": str(args.base), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device), "head_lr": 0.0007, "joint_lora_lr": 0.00002,
        "base_parameters": full_size, "head_parameters": head_size, "parameters_with_adapter": total,
        "trainable_parameters": head_size + sum(p.numel() for p in parameters), "train_rows": len(train),
        "scope": "文本抽取，原段落内选答案和引用，固定零分的缺证选项",
        "secondary_margin": math.log(4), "primary_margin": 0.0,
        "warmup_rows": len(warm), "warmup_sha256": warm_sha,
        "parent_head_sha256": hashlib.sha256(args.head_checkpoint.read_bytes()).hexdigest() if args.head_checkpoint else None,
    }
    dump(args.out / "training-config.json", meta)
    started = time.monotonic()
    step = 0
    with (args.out / "progress.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for epoch, (phase, examples) in enumerate(phases):
            indices = list(range(len(examples)))
            random.Random(args.seed + epoch).shuffle(indices)
            for offset in range(0, len(indices), 8):
                group = indices[offset:offset + 8]
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for i in group:
                    inputs, label = examples[i]
                    source, spans = forward_scores(language, head, inputs, tokenizer.pad_token_id, device)
                    loss = objective(source, spans, label)
                    (loss / len(group)).backward()
                    total_loss += float(loss.detach())
                if step == 0 and both and not any(p.grad is not None and torch.any(p.grad != 0) for p in parameters):
                    raise ValueError("LoRA 在实际语言前向路径中未获得梯度")
                norm = float(torch.nn.utils.clip_grad_norm_([*head.parameters(), *parameters], 1.0, error_if_nonfinite=True))
                optimizer.step()
                step += 1
                print(json.dumps({"step": step, "phase": phase, "epoch": epoch + 1, "loss": total_loss / len(group),
                                  "grad_norm": norm, "seconds": round(time.monotonic() - started, 2)}),
                      file=log, flush=True)
    if both:
        save_adapter(model, args.out / "adapter")
    save_file({k: p.detach().cpu().contiguous() for k, p in head.state_dict().items()}, args.out / "span-head.safetensors")
    # 预测单独封存。生成候选只接触问题、来源及来源身份。
    with torch.inference_mode(), (args.out / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for full in dev:
            row = {key: full[key] for key in ("id", "paper_id", "payload")}
            item = prepare(row, tokenizer, args.occurrence)
            scores = forward_scores(language, head, item, tokenizer.pad_token_id, device)
            print(json.dumps(prediction(row, item, *scores), ensure_ascii=False), file=out, flush=True)
    dump(args.out / "completed.json", {"steps": step, "dev_rows": len(dev), "seconds": round(time.monotonic()-started, 2)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "adapter", "train", "dev", "out"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--arm", required=True, choices=("head", "joint"))
    cli.add_argument("--occurrence", choices=("single", "first", "second", "characters"), default="single")
    cli.add_argument("--epochs", type=int, choices=range(1, 21), default=3)
    cli.add_argument("--seed", type=int, default=3719)
    cli.add_argument("--warmup", type=Path)
    cli.add_argument("--head-checkpoint", type=Path)
    run(cli.parse_args())
