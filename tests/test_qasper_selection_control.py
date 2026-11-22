import pytest

from research_agent.learning.qasper_diagnose import render_context
from research_agent.learning.qasper_selection_control import controlled_selection


def chunks():
    return [
        dict(
            id=str(i),
            document_id="p",
            title="Paper",
            text=text,
            locator="paragraph",
            paragraph_id=str(i),
            start=0,
            end=len(text),
        )
        for i, text in enumerate(("alpha evidence", "alpha repeated", "other condition"))
    ]


def test_every_method_obeys_baseline_actual_cost_and_preserves_baseline():
    records = chunks()
    ranking = [dict(chunk_id=c["id"], score=float(3 - i)) for i, c in enumerate(records)]
    ids = [records[0]["id"]]
    cost = len(render_context(records[:1]))
    result = controlled_selection(records, ranking, ids, cost, len)
    assert result["ce_top8"]["selected_ids"] == ids
    assert all(r["context_budget_units_used"] <= cost for r in result.values())


def test_zero_budget_does_not_use_arbitrary_fallback_budget():
    result = controlled_selection([], [], [], 0, len)
    assert all(r["selected_ids"] == [] and r["context_budget_units_used"] == 0 for r in result.values())


def test_inconsistent_cost_is_rejected():
    records = chunks()
    ranking = [dict(chunk_id=c["id"], score=float(3 - i)) for i, c in enumerate(records)]
    with pytest.raises(ValueError, match="用量与文本"):
        controlled_selection(records, ranking, ["0"], 1, len)


def test_changed_baseline_selection_cannot_pass_as_paired_control():
    records = chunks()
    ranking = [dict(chunk_id=c["id"], score=float(3 - i)) for i, c in enumerate(records)]
    with pytest.raises(ValueError, match="无法复现基线"):
        controlled_selection(records, ranking, ["1"], len(render_context(records[1:2])), len)
