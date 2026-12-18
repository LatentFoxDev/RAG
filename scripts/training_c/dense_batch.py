"""双视图批内左填充。按每行独立对齐引用位置与词元，分开反传两个视图。"""

import torch
from batch16 import collate
from f_consistency import WEIGHTS, distributions, divergence
from f_step import backward, paired, prepare, view


def pack(samples, pad):
    def one_side(i):
        return collate(
            [
                (
                    {
                        k: (
                            v[:, : -y.shape[1]]
                            if k in ("input_ids", "mm_token_type_ids", "attention_mask")
                            else v
                        )
                        for k, v in x.items()
                    },
                    y[0],
                )
                for x, y in (s[i] for s in samples)
            ],
            pad,
        )

    return one_side(0), one_side(1), [(s[2], s[0][1].size(1)) for s in samples]


def encode(ds, ids):
    if not paired(ds, ids[0]) or len(ids) == 1:
        return prepare(ds, ids)
    return pack([prepare(ds, [k]) for k in ids], ds.enc.tokenizer.pad_token_id)


def step(model, batch, n):
    left, right, spec = batch
    if not isinstance(spec, list):
        return backward(model, batch, n)
    first, scores = view(model, left)
    teacher = [
        distributions(scores[i : i + 1, -length:].detach(), s, False) for i, (s, length) in enumerate(spec)
    ]
    (first / (2 * n)).backward()
    base = first.detach() / 2
    del first, scores
    second, scores = view(model, right)
    divergence_sum = torch.stack(
        [
            divergence(teacher[i], distributions(scores[i : i + 1, -length:], s, True))
            for i, (s, length) in enumerate(spec)
        ]
    ).sum(0)
    loss = second / 2 + WEIGHTS[0] * divergence_sum[0] + WEIGHTS[1] * divergence_sum[1]
    (loss / n).backward()
    return torch.stack([base + loss.detach(), base + second.detach() / 2, *divergence_sum.detach()])


def adjust(layers, batch, per_layer):
    from dense_plan import retained

    w, t = batch[0]
    count = retained(w["input_ids"].numel(), t.numel(), per_layer)
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = i >= count
    return count
