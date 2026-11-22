import math

import pytest

from research_agent.learning.qasper_context_vector_fusion import (
    WEIGHTS,
    blend_scores,
    choose_weight,
    train_paper_ids,
)


def test_vector_fusion_renormalizes_and_preserves_endpoints():
    a, b, dot = [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]
    assert blend_scores(a, b, dot, 1.0) == a
    assert blend_scores(a, b, dot, 0.0) == b
    assert blend_scores(a, b, dot, 0.5) == pytest.approx([1 / math.sqrt(2)] * 2)
    assert blend_scores([], [], [], 0.5) == []


def test_vector_fusion_rejects_zero_norm_and_bad_inputs():
    with pytest.raises(ValueError, match="范数"):
        blend_scores([1.0], [-1.0], [-1.0], 0.5)
    with pytest.raises(ValueError, match="无效余弦"):
        blend_scores([float("nan")], [0.0], [0.0], 0.5)
    with pytest.raises(ValueError, match="权重或输入"):
        blend_scores([0.0], [], [0.0], 0.5)


@pytest.mark.parametrize("weight", WEIGHTS)
def test_score_formula_matches_explicit_normalized_vector(weight):
    a = [1.0, 0.0, 0.0]
    b = [0.6, 0.8, 0.0]
    q = [0.0, 0.6, 0.8]

    def dot(x, y):
        return sum(i * j for i, j in zip(x, y, strict=True))

    mixed = [weight * x + (1 - weight) * y for x, y in zip(a, b, strict=True)]
    direct = dot(q, mixed) / math.sqrt(dot(mixed, mixed))
    assert blend_scores([dot(q, a)], [dot(q, b)], [dot(a, b)], weight)[0] == pytest.approx(direct)


def test_select_only_eligible_training_questions_with_ties_to_independent():
    def row(eligible, winners):
        return {
            "highlight_eligible": eligible,
            "metrics": {str(a): {"8": {"highlight": {"complete_any": a in winners}}} for a in WEIGHTS},
        }

    selected, counts = choose_weight([row(True, {0.5, 1.0}), row(False, {0.0})])
    assert selected == 1.0
    assert counts["0.0"] == 0
    with pytest.raises(ValueError, match="没有合格"):
        choose_weight([row(False, {1.0})])


def test_paper_selection_is_deterministic_regardless_of_input_order():
    ids = ["paper-a", "paper-b", "paper-c", "paper-d"]
    assert train_paper_ids(ids, 2) == train_paper_ids(list(reversed(ids)), 2)
    with pytest.raises(ValueError, match="数量"):
        train_paper_ids(ids, 5)
