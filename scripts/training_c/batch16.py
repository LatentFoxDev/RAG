"""每次更新覆盖 16 条样本。每条按自己的回答长度归一化，最后不足 16 条也保留。"""

from collections import defaultdict
from random import Random

import torch
import torch.nn.functional as F

EFFECTIVE = 16
SEED = 20261208


def collate(items, pad_id):
    width = max(x["input_ids"].numel() + y.numel() for x, y in items)
    tail = max(y.numel() for _, y in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    mm = torch.zeros_like(ids)
    labels = torch.full((len(items), tail), -100, dtype=torch.long)
    for i, (x, y) in enumerate(items):
        n = y.numel()
        start = width - x["input_ids"].numel() - n
        ids[i, start:-n] = x["input_ids"].view(-1)
        ids[i, -n:] = labels[i, -n:] = y
        mask[i, start:] = 1
        if "mm_token_type_ids" in x:
            mm[i, start:-n] = x["mm_token_type_ids"].view(-1)
        elif "pixel_values" in x:
            raise ValueError("缺少图片位置标记")
    batch = dict(input_ids=ids, attention_mask=mask, mm_token_type_ids=mm)
    for name in ("pixel_values", "image_grid_thw"):
        values = [x[name] for x, _ in items if name in x]
        if values:
            batch[name] = torch.cat(values)
    return batch, labels


def sample_losses(logits, labels):
    if logits.shape[:2] != labels.shape:
        raise ValueError("回答标签与模型输出不匹配")
    losses = F.cross_entropy(logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return losses.sum(1) / labels.ne(-100).sum(1)


def forward(model, batch, device):
    x, y = batch
    width, tail = x["input_ids"].shape[1], y.shape[1]
    inp = {k: v.to(device) for k, v in x.items()}
    keep = torch.arange(width - tail - 1, width - 1, device=device)
    logits = model(**inp, logits_to_keep=keep, use_cache=False).logits
    return sample_losses(logits, y.to(device))


def bucket(size):
    length, _, images = size
    if images == 0:
        return "text"
    return next((str(n) for n in (4096, 6144, 8192, 12288) if length <= n), "long")


def buckets(sizes):
    groups = defaultdict(list)
    for k, s in sizes.items():
        groups[bucket(s)].append(k)
    return groups


def epoch(sizes):
    rng = Random(SEED)
    ids = list(sizes)
    rng.shuffle(ids)
    return [ids[i : i + EFFECTIVE] for i in range(0, len(ids), EFFECTIVE)]


def parts(keys, sizes, limits):
    # 只在本次更新内排序，让训练顺序保持随机，且重试时不改变样本。
    groups = buckets({k: sizes[k] for k in keys})
    for key, ids in groups.items():
        ids.sort(key=lambda k: sizes[k], reverse=True)
        limit = limits[key]
        for i in range(0, len(ids), limit):
            yield ids[i : i + limit]
