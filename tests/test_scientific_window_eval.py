import pytest

from research_agent.learning.scientific_window_eval import document_content, sorted_by_qwen


def test_window_reranking_respects_budget_and_prior_rank_ties():
    pages = [{"id": f"p{i}"} for i in range(40)]
    scores = [0.0] * 40
    scores[39] = 2.0
    scores[3] = 1.0
    scores[4] = 1.0
    ranked20 = sorted_by_qwen(pages[:20], scores[:20])
    ranked40 = sorted_by_qwen(pages, scores)
    assert len(ranked20) == len(ranked40) == 20
    assert ranked20[:2] == ["p3", "p4"]
    assert ranked40[:3] == ["p39", "p3", "p4"]
    assert "p39" not in ranked20
    with pytest.raises(ValueError):
        sorted_by_qwen(pages, scores[:-1])
    with pytest.raises(ValueError):
        sorted_by_qwen(pages, [float("nan")] * 40)


def test_document_content_uses_the_same_page_quote_as_project_reranking():
    page = {"id": "doc:p1", "text": "page body"}
    candidate = {"id": "doc:p1", "kind": "page", "title": "T", "quote": "Q" * 4001}
    assert document_content(candidate, page) == "T\n" + "Q" * 4000
    assert document_content({**candidate, "quote": None}, page) == "T\npage body"
    with pytest.raises(ValueError):
        document_content(candidate, {"id": "doc:p2", "text": "page body"})
