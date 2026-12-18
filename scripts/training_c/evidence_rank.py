"""E 组只用训练集的换页对照来分配秩。统计时不把目标答案送入模型。"""

import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

SEED = 20261208
PER_KIND = 16
DATA_SHA = "97f55dcf95acfce510e99b3043913632a39f0c87524f0a6220c8647293644b73"
RUN = Path("training_c/sequence")


def allocate(types, scores):
    if not types or len(types) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("校准分数无效")
    groups = defaultdict(list)
    for i, kind in enumerate(types):
        groups[kind].append(i)
    ranks = [16] * len(types)
    for ids in groups.values():
        ids.sort(key=lambda i: scores[i])
        for j in range(len(ids) // 3):
            low, high = ids[j], ids[-1 - j]
            if scores[high] > scores[low]:
                ranks[low], ranks[high] = 8, 24
    if len(set(ranks)) == 1:
        raise ValueError("校准未产生可区分的层，不启动重复的标准 LoRA")
    return ranks


def matched_swap(full, altered):
    """用同一替代页换掉一个未引用页，控制普通换页造成的变化。"""
    if full["payload"]["question"] != altered["payload"]["question"]:
        raise ValueError("换页对的题面不一致")
    changes = [k for k, path in full["images"].items() if altered["images"][k] != path]
    if len(changes) != 1:
        return None
    key = changes[0]
    support = {ref["source_id"] for cl in full["target"]["claims"] for ref in cl["references"]}
    sources = full["payload"]["sources"]
    by_id = {s["source_id"]: s for s in sources}
    candidates = [sid for sid in full["images"] if sid not in support]
    if key not in support or not candidates:
        return None
    donor = next(s for s in altered["payload"]["sources"] if s["source_id"] == key)

    def length(sid):
        s = by_id[sid]
        return len(s.get("text", "")) + sum(len(p["quote"]) for p in s.get("text_evidence", []))

    other = min(candidates, key=lambda sid: abs(length(sid) - length(key)))
    control = {
        **full,
        "images": {**full["images"], other: altered["images"][key]},
        "payload": {
            **full["payload"],
            "sources": [{**donor, "source_id": other} if s["source_id"] == other else s for s in sources],
        },
    }
    return key, other, control


def select(rows, count=PER_KIND):
    indexed = {row["id"]: row for row in rows}
    pools = defaultdict(list)
    used = set()
    choices = [r for r in rows if r["origin"] == "controlled_page_swap"]
    random.Random(SEED).shuffle(choices)
    for variant in choices:
        base_id = variant["id"].split("-")[0] + "-real"
        kind = variant["target"]["status"]
        if base_id in used or len(pools[kind]) >= count:
            continue
        base = indexed[base_id]
        pair = matched_swap(base, variant)
        if pair is not None:
            key, other, ctrl = pair
            pools[kind].append((base, variant, ctrl, key, other))
            used.add(base_id)
    if any(len(pools[k]) != count for k in ("answerable", "insufficient")):
        raise ValueError("独立单页干预样本数不足")
    return pools["answerable"] + pools["insufficient"]


def patterns(ranks):
    rank = {rf"language_model\.layers\.{i}\..*": v for i, v in enumerate(ranks)}
    return {"rank_pattern": rank, "alpha_pattern": {k: 2 * v for k, v in rank.items()}}


def verify_adapter(model, ranks):
    import re

    seen = set()
    for name, layer in model.named_modules():
        if not hasattr(layer, "lora_A") or "default" not in layer.lora_A:
            continue
        match = re.search(r"language_model\.layers\.(\d+)\.", name)
        if match is None:
            raise ValueError(name)
        i = int(match[1])
        if layer.lora_A["default"].weight.shape[0] != ranks[i] or layer.scaling["default"] != 2.0:
            raise ValueError(f"层适配配置错误 {name}")
        seen.add(i)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if seen != set(range(len(ranks))) or n != 16_819_200:
        raise ValueError(f"层覆盖或参数预算不匹配 {seen} {n}")
    return n


def measure(model, enc, cases, device):
    import torch
    from torch.nn.functional import cosine_similarity

    layers = model.model.language_model.layers
    traces = []

    def observe(layer, inputs, output):
        # 相同提示尾部，记录每层新增的残差，避免保存整个长序列。
        traces.append(output[0, -8:].float() - inputs[0][0, -8:].float())

    def read(row):
        traces.clear()
        x, _ = enc.inputs(row, Path.cwd())
        model(**{k: v.to(device) for k, v in x.items()}, use_cache=False, logits_to_keep=1)
        if len(traces) != len(layers):
            raise RuntimeError("采集层数不符")
        return torch.stack(traces), x["input_ids"][0, -8:].tolist()

    hooks = [layer.register_forward_hook(observe) for layer in layers]
    report = []
    try:
        with torch.inference_mode():
            for base, variant, ctrl, key, other in cases:
                x, suffix = read(base)
                y, y_tail = read(variant)
                z, z_tail = read(ctrl)
                if suffix != y_tail or suffix != z_tail:
                    raise ValueError("提示尾部未对齐")
                changed = (1 - cosine_similarity(x, y, dim=-1)).clamp_min(0).mean(-1)
                control = (1 - cosine_similarity(x, z, dim=-1)).clamp_min(0).mean(-1)
                gap = (changed - control) / (changed + control + 1e-6)
                report.append(
                    dict(
                        original=base["id"],
                        variant=variant["id"],
                        key=key,
                        control=other,
                        changed=changed.tolist(),
                        baseline=control.tolist(),
                        scores=gap.tolist(),
                    )
                )
                print("校准进度", len(report), "/", len(cases), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    return report


def calibrate():
    import torch
    from sizes import data, encoder

    from scripts import train_local_vlm as old

    meta, rows = data("C16")
    if meta["sha256"] != DATA_SHA or meta["preview"]:
        raise ValueError("需要正式训练数据")
    torch.manual_seed(SEED)
    device = torch.device("cuda:0")
    old.accelerate_gated_delta()
    model = old.model_load(Path(os.environ["BASE"]), device).eval()
    types = list(model.config.text_config.layer_types)
    report = measure(model, encoder(), select(rows), device)
    scores = [sum(group) / len(report) for group in zip(*(r["scores"] for r in report), strict=True)]
    ranks = allocate(types, scores)
    old.dump(
        RUN / "ranks.json",
        dict(data=DATA_SHA, seed=SEED, types=types, scores=scores, ranks=ranks, cases=report),
    )
    print(json.dumps({"ranks": ranks}))


if __name__ == "__main__":
    calibrate()
