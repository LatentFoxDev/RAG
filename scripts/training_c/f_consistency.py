"""双视图教师强制训练。仅引用编号按置换对齐，答案词元保持原词表。"""

import json
import random
import re
from dataclasses import dataclass

import torch
from position_eval import IDS, reorder
from torch.nn import functional as F

WEIGHTS = (0.10, 0.05)
SEED_F = 20261217


def pair(row):
    rng = random.Random(f"{SEED_F}/{row['id']}")
    order = list(IDS)
    while any(a == b for a, b in zip(IDS, order, strict=True)):
        rng.shuffle(order)
    mapping = dict(zip(IDS, order, strict=True))
    # 复用已验证的图文、编号与引用双射，训练记录没有评测专用的引用组。
    if "gold_source_groups" in row:
        raise ValueError("禁止将评估数据用于训练")
    other = reorder(dict(row, gold_source_groups=[]), mapping)
    del other["gold_source_groups"]
    # 交替选择停止梯度的一侧，防止仅从检索原序蒸馏。
    if rng.getrandbits(1):
        return other, row, {b: a for a, b in mapping.items()}
    return row, other, mapping


@dataclass(frozen=True)
class Alignment:
    answer: list
    refs: list
    digits: list
    remapped: list


def tokens(tokenizer, row):
    text = json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
    tok = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = [m.span(1) for m in re.finditer(r'"text":"((?:\\.|[^"\\])*)"', text)]
    refs = [m.span(1) for m in re.finditer(r'"source_id":"P([1-8])"', text)]
    claims = row["target"]["claims"]
    if len(spans) != len(claims) or len(refs) != sum(len(c["references"]) for c in claims):
        raise ValueError(row["id"])
    answer, pos = [], []
    for i, (a, b) in enumerate(tok.offset_mapping):
        if (a, b) in refs:
            pos.append(i)
        elif any(a < end and start < b for start, end in spans):
            answer.append(i)
    if not answer or not pos or len(pos) != len(refs):
        raise ValueError(f"{row['id']} 回答为空或引用不是单独的数字词元")
    return answer, pos, list(tok.input_ids) + [tokenizer.eos_token_id]


def align(tokenizer, left, right, mapping):
    a, r, x = tokens(tokenizer, left)
    b, s, y = tokens(tokenizer, right)
    digits = [tokenizer.encode(k[1:], add_special_tokens=False) for k in IDS]
    if not all(len(v) == 1 for v in digits):
        raise ValueError("编号分词不兼容")
    ids = [v[0] for v in digits]
    dest = [ids[IDS.index(mapping[k])] for k in IDS]
    if len(set(ids)) != 8 or (a, r) != (b, s) or len(x) != len(y):
        raise ValueError(left["id"])
    if [dest[ids.index(t)] if i in r else t for i, t in enumerate(x)] != y:
        raise ValueError("置换后除引用编号外的标签必须相同")
    return Alignment(a, r, ids, dest), x, y


def distributions(logits, spec, student):
    # 学生侧按教师的页面顺序重新排列 8 个数字的概率。
    digits = spec.remapped if student else spec.digits
    ans = logits[0, spec.answer].float()
    refs = logits[0, spec.refs][:, digits].float()
    return tuple(F.log_softmax(t, -1) for t in (ans, refs))


def divergence(teacher, student):
    return torch.stack(
        [
            F.kl_div(q, p.detach(), log_target=True, reduction="batchmean")
            for p, q in zip(teacher, student, strict=True)
        ]
    )
