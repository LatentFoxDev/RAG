import pytest

from research_agent.learning.qasper_diagnose import render_context
from research_agent.learning.qasper_packing_control import compare_to_backfill, select_budget_fill


def records():
    chunks = [dict(id=str(i), title="T", text=text) for i, text in enumerate(("x" * 200, "a", "b", "c"))]
    ranking = [dict(chunk_id=c["id"], score=float(4 - i)) for i, c in enumerate(chunks)]
    return chunks, ranking


def test_backfill_reaches_beyond_original_topk_without_exceeding_budget_or_capacity():
    chunks, ranking = records()
    budget = len(render_context(chunks[1:3]))
    result = select_budget_fill(chunks, ranking, budget, 2, len)
    assert result["selected_ids"] == ["1", "2"]
    assert result["context_budget_units_used"] == budget


@pytest.mark.parametrize("budget", [0, 1])
def test_empty_or_unusable_budget_returns_no_context(budget):
    chunks, ranking = records()
    assert select_budget_fill(chunks, ranking, budget, 8, len)["selected_ids"] == []


def test_backfill_does_not_change_ranking_if_all_topk_fit():
    chunks, ranking = records()
    assert select_budget_fill(chunks, ranking, 10000, 2, len)["selected_ids"] == ["0", "1"]
    with pytest.raises(ValueError, match="完整固定候选"):
        select_budget_fill(chunks, ranking[:-1], 1000, 8, len)
    with pytest.raises(ValueError, match="顺序"):
        select_budget_fill(chunks, list(reversed(ranking)), 1000, 8, len)


def test_comparison_uses_new_reference_without_mutating_old_results():
    def selected(complete):
        return dict(
            paragraph=dict(complete_any=complete, best_reference_fraction=float(complete)),
            context_budget_units_used=10,
        )

    row = dict(
        query_id="q",
        paper_id="p",
        paragraph_eligible=True,
        methods=dict(ce_top8=selected(False), ce_budget_fill=selected(True), lexical_mmr=selected(False)),
    )
    report = compare_to_backfill([row], "lexical_mmr", "paragraph")
    assert report["transitions"]["regressed"] == 1
    assert report["methods"]["ce_budget_fill"]["complete_context_count"] == 1
    original = compare_to_backfill([row], "ce_top8", "paragraph")
    assert original["methods"]["original_ce_top8"]["complete_context_count"] == 0
    assert row["methods"]["ce_top8"]["paragraph"]["complete_any"] is False
