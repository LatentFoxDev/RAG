"""单卡顺序反向传播。双视图的监督损失各占一半，每个原样本仍只计一次。"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from batch16 import collate, forward, parts, sample_losses
from f_consistency import WEIGHTS, align, distributions, divergence, pair
from train16 import DEVICE


@lru_cache(maxsize=1)
def shuffled_sizes():
    return json.loads(Path("training_f/audit.json").read_bytes())["shuffled_sizes"]


def paired(ds, k):
    return ds.rows[k]["origin"] == "real_top8"


def groups(ds, keys, limits):
    # C 的分桶与顺序不变。遇到双视图样本，则在原位置单独处理。
    for ids in parts(keys, ds.sizes, limits):
        pending = []
        for k in ids:
            if paired(ds, k):
                if pending:
                    yield pending
                    pending = []
                yield [k]
            else:
                pending.append(k)
        if pending:
            yield pending


def prepare(ds, ids):
    k = ids[0]
    if not paired(ds, k):
        return ds.batch(ids), None, None
    if len(ids) != 1:
        raise ValueError("每次处理一对")
    a, b, mapping = pair(ds.rows[k])
    spec, x, y = align(ds.enc.tokenizer, a, b, mapping)

    def encode(row, target):
        prompt, _ = ds.enc.inputs(row, Path.cwd())
        size = [prompt["input_ids"].numel() + len(target), len(target), len(row["images"])]
        expected = ds.sizes[k] if row is ds.rows[k] else shuffled_sizes()[k]
        if size != expected:
            raise ValueError((k, size, expected))
        return collate([(prompt, torch.tensor(target))], ds.enc.tokenizer.pad_token_id)

    return encode(a, x), encode(b, y), spec


def view(model, batch):
    x, y = batch
    inputs = {k: v.to(DEVICE) for k, v in x.items()}
    width, tail = x["input_ids"].size(1), y.size(1)
    keep = torch.arange(width - tail - 1, width - 1, device=DEVICE)
    logits = model(**inputs, logits_to_keep=keep, use_cache=False).logits
    return sample_losses(logits, y.to(DEVICE)).sum(), logits


def backward(model, batch, n):
    left, right, spec = batch
    if spec is None:
        ce = forward(model, left, DEVICE).sum()
        (ce / n).backward()
        return torch.stack([ce.detach(), ce.detach(), ce.new_zeros(()), ce.new_zeros(())])
    first, scores = view(model, left)
    teacher = distributions(scores.detach(), spec, False)
    (first / (2 * n)).backward()
    base = first.detach() / 2
    del first, scores
    second, scores = view(model, right)
    kl = divergence(teacher, distributions(scores, spec, True))
    loss = second / 2 + WEIGHTS[0] * kl[0] + WEIGHTS[1] * kl[1]
    (loss / n).backward()
    return torch.stack([base + loss.detach(), base + second.detach() / 2, *kl.detach()])
