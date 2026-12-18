"""合成双视图的编号、引用梯度和配对报告测试。"""

from types import SimpleNamespace

import pytest
import torch
from f_compare import matched, score
from f_consistency import Alignment, align, distributions, divergence, pair
from position_eval import IDS
from test_position_eval import case


class CharTokenizer:
    eos_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        return SimpleNamespace(
            input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))]
        )


def test_pair_alignment_and_mask():
    row = case(1)
    with pytest.raises(ValueError):
        pair(row)
    del row["gold_source_groups"]
    row["target"]["claims"][0]["text"] = '回答 "P1" 为 42'
    directions = set()
    for i in range(20):
        row["id"] = str(i)
        left, right, m = pair(row)
        directions.add(left is row)
        assert all(k != v and left["images"][k] == right["images"][v] for k, v in m.items())
        spec, x, y = align(CharTokenizer(), left, right, m)
        assert [i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b] == spec.refs
        assert "42" in "".join(chr(x[j]) for j in spec.answer)
        assert not set(spec.refs).intersection(spec.answer)
    assert directions == {True, False}


def test_permuted_distribution_and_gradient():
    spec = Alignment([0], [1], [1, 2, 3], [3, 1, 2])
    left = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 2.0, 1.0]]], requires_grad=True)
    right = left.detach().clone()
    right[0, 1, spec.remapped] = left.detach()[0, 1, spec.digits]
    p = distributions(left, spec, False)
    assert torch.allclose(divergence(p, distributions(right, spec, True)), torch.zeros(2), atol=1e-6)
    wrong = left.detach().clone()
    wrong[0, 0, 0] += 2
    wrong.requires_grad_()
    bad = divergence(p, distributions(wrong, spec, True))
    assert (bad > 0).all()
    bad.sum().backward()
    assert left.grad is None and torch.isfinite(wrong.grad).all()
    assert wrong.grad[0, 1, 0] == 0 and wrong.grad[0, 1, 1:].abs().sum() > 0


def test_reference_coverage_and_matched():
    row = case(2)
    row["target"]["status"] = "answerable"
    for k, s in zip(IDS, row["payload"]["sources"], strict=True):
        s["image_sha256"] = k
    p = dict(
        id="2",
        gold=row["target"],
        question=row["payload"]["question"],
        citations=["P1", "P5"],
        scores={"json_valid": True},
    )
    assert not score(row, p, row)["covered"]
    row["gold_source_groups"].pop(1)
    assert score(row, p, row)["covered"]
    r = dict(type="multipage", groups=row["gold_source_groups"])
    data = {"orig": {"2": r}}
    for key, first in zip(("shuffle", "extra1", "extra2"), ("P1", "P2", "P4"), strict=True):
        data[key] = {"2": {"F": dict(first=first, pages=["P2"] if first != "P4" else [])}}
    assert matched(data, "F") == [1, 2, 1, 4]
