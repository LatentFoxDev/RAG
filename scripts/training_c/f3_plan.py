"""三卡仅拆分同一个全局更新中的样本。双视图始终在同一卡。"""

import math


def partition(keys, sizes, shuffled):
    if len(keys) < 3 or len(keys) != len(set(keys)):
        raise ValueError("三卡样本数或编号有误")

    def cost(k):
        return sizes[k][0] + (shuffled[k][0] if k in shuffled else 0)

    loads = [0, 0, 0]
    groups = [[], [], []]
    for key in sorted(keys, key=cost, reverse=True):
        i = min(range(3), key=loads.__getitem__)
        groups[i].append(key)
        loads[i] += cost(key)
    return groups


def rate(step, total, lr):
    if not 1 <= step <= total:
        raise ValueError(step)
    warm = math.ceil(total * 0.05)
    return lr * (step / warm if step <= warm else max(0.20, 1 - (step - 1 - warm) / (total - warm)))


def weight(count, total):
    if not 0 < count <= total:
        raise ValueError((count, total))
    return count / total
