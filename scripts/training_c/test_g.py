"""训练目录外的可复现小样本测试。"""

import pytest
from g_data import design
from g_plan import divergence_point, plan, ranking


def test_counterfactual_values():
    for split, n in [("train", 480), ("hold", 48)]:
        for i in range(n):
            a, b = design(i, split)
            assert a["question"] == b["question"]
            assert a["answer"] != b["answer"]
            for d in (a, b):
                col = [r[d["column"]] for r in d["values"]]
                if d["high"]:
                    assert d["answer"] == "Model " + d["labels"][col.index(max(col))]
                else:
                    assert d["answer"] == f"{col[d['row']] / 10:.1f}%"
            assert sorted(col) == sorted(r[d["column"]] for r in a["values"])


def test_partition():
    costs = {str(k): k % 350 for k in range(8344)}
    s = plan(costs)
    assert s == plan(costs)
    assert len(s) == 348
    assert [len(g) for g in s[-1]] == [5, 5, 6]
    assert all(len(g) == 8 for slot in s[:-1] for g in slot)
    assert sorted(k for slot in s for g in slot for k in g) == sorted(costs)


def test_gradient():
    import torch

    assert divergence_point([0, 1, 2], [0, 1, 3]) == (2, 2, 3)
    with pytest.raises(ValueError):
        divergence_point([0, 1], [0, 1])
    z = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    loss = ranking(z, 2, 3)
    assert loss.item() == 2.0
    loss.backward()
    assert z.grad.tolist() == [0.0, 0.0, -1.0, 1.0]
    assert ranking(z, 3, 2).item() == 0.0
