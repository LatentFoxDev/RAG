"""在合成页面上验证乱序、重编号、对照和引用映射。"""

import copy
from collections import Counter

import pytest
from position_eval import IDS, permutations, reorder


def case(index):
    return dict(
        id=str(index),
        origin="figure",
        images={sid: f"pages/{sid}.png" for sid in IDS},
        payload=dict(
            question="示例问题",
            sources=[
                dict(source_id=sid, page_number=i + 1, text_evidence=[{"quote": sid}])
                for i, sid in enumerate(IDS)
            ],
        ),
        target=dict(claims=[{"references": [{"source_id": "P1", "quote": ""}]}]),
        gold_source_groups=[["P1", "P3"], [], ["P5"]],
    )


def test_balanced_derangement():
    rows = [case(n) for n in range(10)]
    orders = permutations(rows)
    assert orders == permutations(rows)
    counts = Counter(order["P1"] for order in orders.values())
    assert set(counts) == set(IDS[1:]) and max(counts.values()) == 2
    for order in orders.values():
        assert set(order.values()) == set(IDS)
        assert all(k != v for k, v in order.items())


def test_images_text_and_references_move_together():
    row = case(0)
    original = copy.deepcopy(row)
    order = permutations([row])["0"]
    main = reorder(row, order)
    fixed = reorder(row, order, True)
    assert row == original
    assert (
        fixed["target"] == original["target"]
        and fixed["gold_source_groups"] == original["gold_source_groups"]
    )
    assert tuple(main["images"]) == IDS
    assert list(main["images"].values()) == list(fixed["images"].values())
    assert main["target"]["claims"][0]["references"][0]["source_id"] == order["P1"]
    assert main["gold_source_groups"] == [[order["P1"], order["P3"]], [], [order["P5"]]]
    for s, t in zip(main["payload"]["sources"], fixed["payload"]["sources"], strict=True):
        assert order[t["source_id"]] == s["source_id"]
        assert s == {**t, "source_id": s["source_id"]}
        assert main["images"][s["source_id"]] == original["images"][t["source_id"]]


def test_invalid_mapping():
    with pytest.raises(ValueError):
        reorder(case(0), dict.fromkeys(IDS, "P1"))


def test_multi_changes_first_page_and_preserves_control_ids():
    from position_multi import supplement

    rows = [dict(case(n), origin="multipage") for n in range(10)]
    original = permutations(rows)
    results = list(supplement(rows, original))
    assert len({row["id"] for row, _ in results}) == 30
    for i, row in enumerate(rows):
        control, first = results[i]
        assert first == original[row["id"]]
        assert control["target"] == row["target"]
        orders = [results[j][1] for j in (i, i + 10, i + 20)]
        assert len({next(s for s in IDS if m[s] == "P1") for m in orders}) == 3
        assert all(k != v for m in orders for k, v in m.items())
