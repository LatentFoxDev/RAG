"""训练同题的保留、撤去原段两种候选输入，对照额外配对区分损失。"""

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from scripts.train_local_vlm import accelerate_gated_delta, dump, model_load, save_adapter
from scripts.train_local_vlm_extractive_reader import (
    forward_scores,
    objective,
    prepare,
    supervision,
    verified_rows,
)


def paired_rows(rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = row["paper_id"], row["provenance"]["question_id"], row["payload"]["question"]
        status = row["target"]["status"]
        if status in pairs[key]:
            raise ValueError("同一研究者问题重复登记相同监督状态")
        pairs[key][status] = row
    result = []
    for key, group in sorted(pairs.items()):
        if set(group) != {"answerable", "insufficient"}:
            raise ValueError("贴出原文和撤证样本没有完整配对")
        positive, negative = group["answerable"], group["insufficient"]
        def originals(row):
            return {(s["chunk_id"], s["text"]) for s in row["payload"]["sources"]}
        if len(originals(positive) & originals(negative)) != 2:
            raise ValueError(f"{key[0]} 同论文配对的共同段落数量异常")
        result.append((positive, negative))
    return result


def paired_loss(positive, negative, labelled_source, cutoff):
    import torch.nn.functional as F

    present = positive[labelled_source] - positive[-1]
    removed = negative[:-1].max() - negative[-1]
    relative = F.softplus(2.0 - (present - removed))
    calibrated = (F.softplus(cutoff + 0.5 - present) + F.softplus(removed - cutoff + 0.5)) / 2
    return (relative + calibrated) / 2


def main(args):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    rows, data_sha = verified_rows(args.train, "train")
    pairs = paired_rows(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(4211)
    device = torch.device("cuda")
    accelerate_gated_delta()
    base = model_load(args.base, device)
    model = PeftModel.from_pretrained(base, args.parent / "adapter", is_trainable=True).eval()
    language = model.get_base_model().model.language_model
    head = torch.nn.Linear(base.config.text_config.hidden_size, 3, device=device)
    head_path = args.parent / "span-head.safetensors"
    head.load_state_dict(load_file(head_path), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    size = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
    if size > 1_000_000_000:
        raise ValueError("配对模型超过十亿参数")
    examples = []
    for pair in pairs:
        encoded = []
        for row in pair:
            item = prepare(row, tokenizer, "second")
            encoded.append((item, supervision(row, item[1])))
        examples.append(encoded)
    params = [p for p in language.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": list(head.parameters()), "lr": 0.00025},
                                   {"params": params, "lr": 0.00001}], weight_decay=0.01, fused=True)
    cutoff = math.log(4)
    dump(args.out / "training-config.json", {
        "arm": "joint", "objective": args.objective, "occurrence": "second", "seed": 4211,
        "parent_head_sha256": hashlib.sha256(head_path.read_bytes()).hexdigest(),
        "parent_adapter_sha256": hashlib.sha256((args.parent / "adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
        "train_sha256": data_sha, "pairs": len(pairs), "epochs": 2, "pairs_per_step": 4,
        "parameters_with_adapter": size, "deployment_threshold": cutoff,
        "pair_loss_weight": 0.25 if args.objective == "margin" else 0,
        "head_lr": 0.00025, "lora_lr": 0.00001, "gpu": torch.cuda.get_device_name(device),
    })
    start = time.monotonic()
    step = 0
    with (args.out / "progress.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for epoch in range(2):
            order = list(range(len(pairs)))
            random.Random(4211 + epoch).shuffle(order)
            for offset in range(0, len(order), 4):
                group = order[offset:offset+4]
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for idx in group:
                    pred = [forward_scores(language, head, item, tokenizer.pad_token_id, device)
                            for item, _ in examples[idx]]
                    target = [y for _, y in examples[idx]]
                    loss = sum(objective(*p, y) for p, y in zip(pred, target, strict=True)) / 2
                    if args.objective == "margin":
                        loss = loss + 0.25 * paired_loss(pred[0][0], pred[1][0], target[0][0], cutoff)
                    (loss / len(group)).backward()
                    total += float(loss.detach())
                norm = float(torch.nn.utils.clip_grad_norm_([*params, *head.parameters()], 1.0, error_if_nonfinite=True))
                optimizer.step()
                step += 1
                print(json.dumps({"step":step,"epoch":epoch+1,"loss":total/len(group),"grad_norm":norm,
                                  "seconds":round(time.monotonic()-start,2)}),file=log,flush=True)
    save_adapter(model, args.out / "adapter")
    save_file({name:t.detach().cpu().contiguous() for name,t in head.state_dict().items()}, args.out / "span-head.safetensors")
    dump(args.out/"completed.json", {"steps": step, "pairs_per_epoch": len(pairs), "seconds": round(time.monotonic()-start,2)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base","parent","train","out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--objective", choices=("sft", "margin"), required=True)
    main(cli.parse_args())
