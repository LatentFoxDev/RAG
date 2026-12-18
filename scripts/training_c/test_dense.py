import sys
from types import SimpleNamespace

import pytest
from dense_plan import batches, distribute, fixed24, retained


def test_fixed24_keeps_prefix_and_uses_tail_once():
    sizes = {i: [1400 + (i * 313) % 15000, 55, 8] for i in range(1541)}
    paired = {i: s for i, s in sizes.items() if i % 3 == 0}
    prefix = [[[0, 1, 2], [3, 4, 5], [6, 7, 8]]]
    # 保留一个已完成更新，测试 1532 条剩余样本。
    rest = [i for i in sizes if i >= 9]
    original = prefix + distribute(rest, sizes, paired, 1, 3)
    new = fixed24(original, 1, sizes, paired)
    assert new[:1] == prefix and len(new) == 65
    assert all(list(map(len, g)) == [8, 8, 8] for g in new[1:-1])
    assert list(map(len, new[-1])) == [7, 7, 6]
    assert sorted(k for slots in new for local in slots for k in local) == list(sizes)
    assert fixed24(original, 1, sizes, paired) == new
    assert original[1] != new[1]


@pytest.mark.parametrize("p", [1, 2])
def test_complete_token_buckets(p):
    sizes = {k: [2000 + (k * 163) % 12600, 40, 4] for k in range(2424)}
    pairs = {k: sizes[k] for k in range(814)}
    plan = distribute(list(sizes), sizes, pairs, p, 3)
    seen = []
    for group in plan:
        for g in group:
            assert g and any(k in pairs for k in g) and any(k not in pairs for k in g)
            for b in batches(g, sizes, pairs, p, 4):
                assert b and len({k in pairs for k in b}) == 1
                assert len(b) <= (p if b[0] in pairs else 4)
                assert max(sizes[k][0] for k in b) * len(b) <= 24800
                seen.extend(b)
    assert sorted(seen) == list(sizes)
    assert retained(11000, 80, 0.00015) > retained(22000, 160, 0.00015)
    assert retained(1200, 10, 0) == 0


def test_two_view_gradient_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "train16", SimpleNamespace(DEVICE="cpu"))
    from batch16 import collate
    from dense_batch import pack, step
    from f_consistency import Alignment
    from f_step import backward

    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(10, 10)

        def forward(self, input_ids, logits_to_keep, **kwargs):
            return SimpleNamespace(logits=self.emb(input_ids[:, logits_to_keep]))

    def sample(n):
        x = dict(input_ids=torch.tensor([[1, 3, 5, 2] + [4] * n]))

        def side(y):
            return collate([(x, torch.tensor(y))], 0)

        return (
            side([2, 1, 4] + [6] * n),
            side([2, 3, 4] + [6] * n),
            Alignment([0, 2], [1], [1, 2, 3], [3, 1, 2]),
        )

    torch.manual_seed(16)
    m = MockModel()
    items = [sample(1), sample(4)]
    expect = sum(backward(m, b, 2) for b in items)
    grad = m.emb.weight.grad.clone()
    m.zero_grad()
    actual = step(m, pack(items, 0), 2)
    torch.testing.assert_close(actual, expect)
    torch.testing.assert_close(m.emb.weight.grad, grad)
