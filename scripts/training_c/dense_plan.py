"""按长度构造三卡工作量相近的混合更新，保留全部样本。"""

import random


def fixed24(plan, completed, sizes, paired):
    """保留已完成的更新。将剩余样本按既定次序每 24 条重组，组内按工作量均衡分卡。"""
    if not 0 <= completed < len(plan):
        raise ValueError("切换位置不在剩余训练范围内")
    remaining = [k for slots in plan[completed:] for local in slots for k in local]
    if len(remaining) % 24 in (1, 2):
        raise ValueError("不足三条的末批无法分给三张卡")
    result = plan[:completed]
    for offset in range(0, len(remaining), 24):
        keys = remaining[offset : offset + 24]
        capacity = [len(keys) // 3 + int(i < len(keys) % 3) for i in range(3)]
        costs = {k: sizes[k][0] + (paired[k][0] if k in paired else 0) for k in keys}
        slots = [[], [], []]
        loads = [0, 0, 0]
        for k in sorted(keys, key=costs.get, reverse=True):
            i = min((j for j in range(3) if len(slots[j]) < capacity[j]), key=loads.__getitem__)
            slots[i].append(k)
            loads[i] += costs[k]
        result.append(slots)
    return result


def distribute(keys, sizes, paired, pair_cap, seed):
    if pair_cap not in (1, 2) or len(keys) != len(set(keys)):
        raise ValueError("批量参数或样本编号异常")
    pairs = sorted((k for k in keys if k in paired), key=lambda k: sizes[k][0])
    plain = sorted((k for k in keys if k not in paired), key=lambda k: sizes[k][0], reverse=True)
    n = max(1, round(len(pairs) / (3 * pair_cap)))
    if min(len(pairs), len(plain)) < 3 * n:
        n = min(len(pairs), len(plain)) // 3
    if not n:
        raise ValueError("双视图或普通样本不足")
    plan = []
    for i in range(n):
        slots = [[] for _ in range(3)]
        for group in [pairs, plain]:
            chunk = group[i * len(group) // n : (i + 1) * len(group) // n]
            for j, k in enumerate(chunk):
                slots[j % 3].append(k)
        plan.append(slots)
    random.Random(seed).shuffle(plan)
    actual = [k for slots in plan for group in slots for k in group]
    if sorted(keys) != sorted(actual):
        raise ValueError("样本覆盖不完整")
    return plan


def batches(local, sizes, paired, pcap, cap):
    # 同一个 microbatch 的样本使用相同类型的损失。限制补齐后的输入和回答总长度。
    ids = []
    for k in local:
        pair = k in paired
        group = ids + [k]
        if ids and (
            pair != (ids[0] in paired)
            or len(group) > (pcap if pair else cap)
            or max(sizes[x][0] for x in group) * len(group) > 24800
            or max(sizes[x][1] for x in group) * len(group) > 1450
        ):
            yield ids
            ids = []
        ids.append(k)
    if ids:
        yield ids


def retained(tokens, tail, per_layer):
    # 最多使用约 20 GiB。基线由 C 组各长度桶的压测估计；实际 OOM 会回退。
    if not per_layer:
        return 0
    available = 20.3 - 4.65 - 0.00039 * tokens - 0.0028 * tail
    return max(0, min(24, int(available / (tokens * per_layer))))
