from copy import deepcopy

import pytest

from research_agent.learning.scientific_fusion_score import POLICIES, verify_row


def test_candidate_plan_checks_identity_budget_and_disallows_labels():
    candidates = [{"id": f"p{i}", "kind": "page", "title": "paper", "quote": None} for i in range(40)]
    pages = {f"p{i}": {"id": f"p{i}", "text": "text"} for i in range(40)}
    variants = {"rrf20": candidates[:20], "rrf40": candidates}
    variants.update({key: candidates[:20] for key in POLICIES})
    row = {"query_id": 1, "variants": variants}
    verify_row(row, pages)
    with pytest.raises(ValueError, match="labels"):
        verify_row({**row, "gold": {"p0": 1}}, pages)
    broken = deepcopy(row)
    broken["variants"][POLICIES[0]][-1] = broken["variants"][POLICIES[0]][0]
    with pytest.raises(ValueError, match="duplicates"):
        verify_row(broken, pages)
    broken = deepcopy(row)
    broken["variants"]["rrf20"] = list(reversed(broken["variants"]["rrf20"]))
    with pytest.raises(ValueError, match="prefix"):
        verify_row(broken, pages)
