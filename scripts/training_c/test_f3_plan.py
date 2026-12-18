"""按全局样本数归一化，检查三卡尾批与学习率连续性。"""

import random

import pytest
from f3_plan import partition, rate, weight


@pytest.mark.parametrize("n", [8, 16])
def test_weighted_updates(n):
    rng = random.Random(20261214)
    keys = list(range(n))
    sizes = {i: [rng.randint(1000, 19000), 20, 8] for i in keys}
    extra = {i: sizes[i] for i in keys if i % 4 == 1}
    groups = partition(keys, sizes, extra)
    assert len(groups) == 3 and all(groups)
    assert sorted(k for group in groups for k in group) == keys
    assert groups == partition(keys, sizes, extra)
    # 合成标量梯度，卡上取均值后，再按各卡样本数做全局加权。
    per_sample = [float(i * i) for i in keys]
    average = sum(weight(len(g), n) * sum(per_sample[k] for k in g) / len(g) for g in groups)
    assert average == pytest.approx(sum(per_sample) / n)


def test_rate_matches_previous_schedule():
    assert rate(300, 492, 8e-5) == pytest.approx(3.3062098501070666e-5)
    assert rate(301, 492, 8e-5) < rate(300, 492, 8e-5)
    assert rate(492, 492, 8e-5) == pytest.approx(1.6e-5)
    with pytest.raises(ValueError):
        rate(493, 492, 8e-5)
    with pytest.raises(ValueError):
        partition([1, 2, 2], {}, {})


def test_gradient_sum_on_uneven_partition():
    torch = pytest.importorskip("torch")
    x = torch.arange(16, dtype=torch.float32) / 8
    y = x.square() + 0.25
    groups = [list(range(4)), list(range(4, 9)), list(range(9, 16))]

    def grad(g):
        p = torch.tensor(0.25, requires_grad=True)
        return torch.autograd.grad((p * x[g] - y[g]).square().mean(), p)[0]

    expected = grad(list(range(16)))
    actual = sum(weight(len(g), 16) * grad(g) for g in groups)
    torch.testing.assert_close(expected, actual)
