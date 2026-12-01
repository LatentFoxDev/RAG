"""Validate frozen candidate strategies without a model or reference labels."""

import pytest

from research_agent.learning.scientific_fusion_replay import (
    build_variants,
    mmr_rank,
    reserve_one_per_single_route,
    weighted_rrf,
)


def page(n):
    return {
        "id": f"d:p{n}",
        "document_id": "d",
        "page_number": n,
        "title": "paper",
        "locator": f"第 {n} 页",
        "text": f"page text {n}",
    }


def test_variants_keep_original_quote_and_page_identity():
    pages = [page(n) for n in range(1, 5)]
    text = [
        {
            "id": "c1",
            "document_id": "d",
            "title": "paper",
            "text": "verbatim",
            "locator": "第 1 页 · 字符 1–8",
        },
        {"id": "c2", "document_id": "d", "title": "paper", "text": "other", "locator": "第 2 页 · 字符 1–5"},
    ]
    variants = build_variants(text, pages, [{"id": "d:p1"}, {"id": "d:p3"}])
    for results in variants.values():
        assert len({r["id"] for r in results}) == len(results)
        item = next(r for r in results if r["id"] == "d:p1")
        assert item["quote"] == "verbatim"
        assert item["document_id"] == "d"
    assert variants["rrf20"] == variants["rrf40"]


def test_weighted_rrf_validates_and_boosts_visual_route():
    items = [
        {"id": "t", "score": 1 / 61, "ranks": {"text": 1}},
        {"id": "v", "score": 1 / 61, "ranks": {"visual": 1}},
    ]
    assert [r["id"] for r in weighted_rrf(items, 1, 2)] == ["v", "t"]
    assert items[0]["score"] == pytest.approx(1 / 61)
    with pytest.raises(ValueError):
        weighted_rrf(items, 0, 1)


def test_mmr_and_quota_no_label_leak_and_no_new_candidates():
    items = [
        {"id": "a", "score": 0.2, "ranks": {"text": 1, "visual": 1}, "text": "alpha beta"},
        {"id": "b", "score": 0.19, "ranks": {"text": 2}, "text": "alpha beta"},
        {"id": "c", "score": 0.18, "ranks": {"visual": 2}, "text": "different evidence"},
    ]
    assert [r["id"] for r in reserve_one_per_single_route(items, 2)] == ["b", "c"]
    assert [r["id"] for r in mmr_rank(items, 2, 0.5)] == ["a", "c"]
    assert len(mmr_rank(items, 20)) == 3
