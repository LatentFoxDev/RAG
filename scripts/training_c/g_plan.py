"""一对反事实算一个更新样本，按视觉和文本长度均衡分配三卡。"""

import random


def divergence_point(a, b):
    for i, (yes, no) in enumerate(zip(a, b)):
        if yes != no:
            return i, yes, no
    raise ValueError("没有可区分的目标")


def plan(costs):
    keys = sorted(costs)
    random.Random(20261215).shuffle(keys)
    result = []
    for i in range(0, len(keys), 24):
        group = keys[i : i + 24]
        slots = [[], [], []]
        for j, k in enumerate(sorted(group, key=costs.get, reverse=True)):
            pos = j % 3
            slots[2 - pos if (j // 3) % 2 else pos].append(k)
        result.append(slots)
    return result


def ranking(logits, yes, no):
    import torch

    # 两个答案到分叉点之前的前缀完全相同。差值等于该位置的对数概率差。
    return torch.relu(1.0 - (logits[yes].float() - logits[no].float()))
