import torch
from batch16 import collate, epoch, forward, parts


def example(prompt, target, image=False):
    x = {"input_ids": torch.tensor([prompt])}
    if image:
        x.update(
            mm_token_type_ids=torch.tensor([[1] + [0] * (len(prompt) - 1)]),
            pixel_values=torch.tensor([[prompt[0]]]),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
        )
    return x, torch.tensor(target)


def test_alignment_and_images():
    a = example([3, 4, 5], [1, 2, 3], True)
    b = example([6, 7], [4], True)
    x, y = collate([a, b], 0)
    assert x["input_ids"].tolist() == [[3, 4, 5, 1, 2, 3], [0, 0, 0, 6, 7, 4]]
    assert x["attention_mask"][1].tolist() == [0, 0, 0, 1, 1, 1]
    assert x["mm_token_type_ids"][1].tolist() == [0, 0, 0, 1, 0, 0]
    assert x["pixel_values"].flatten().tolist() == [3, 6]
    assert y.tolist() == [[1, 2, 3], [-100, -100, 4]]


def test_no_drop():
    sizes = {i: (2000 + i * 400, 3, i % 3) for i in range(39)}
    plan = epoch(sizes)
    assert [len(g) for g in plan] == [16, 16, 7]
    assert sorted(sum(plan, [])) == list(sizes)
    for g in plan:
        batches = list(parts(g, sizes, dict(text=8, long=1, **{"4096": 4, "6144": 4, "8192": 2, "12288": 1})))
        assert sorted(sum(batches, [])) == sorted(g)


def test_exact_mean_gradient():
    table = torch.nn.Parameter(torch.randn(9, 9))

    def model(input_ids, logits_to_keep, **other):
        from types import SimpleNamespace

        return SimpleNamespace(logits=table[input_ids[:, logits_to_keep]])

    a, b, c = example([3, 4, 5], [2, 1, 3]), example([1, 2], [4]), example([1, 2, 3], [4, 5])
    for items in [[a, b], [c]]:
        (forward(model, collate(items, 0), "cpu").sum() / 3).backward()
    got = table.grad.clone()
    table.grad = None
    loss = torch.nn.functional.cross_entropy
    expected = (loss(table[[5, 2, 1]], a[1]) + loss(table[[2]], b[1]) + loss(table[[3, 4]], c[1])) / 3
    expected.backward()
    torch.testing.assert_close(table.grad, got)
