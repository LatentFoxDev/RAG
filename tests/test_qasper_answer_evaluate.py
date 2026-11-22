import pytest

from research_agent.learning.qasper_answer_evaluate import answer_f1, paired_interval


def test_lexical_answer_f1_normalization_and_partial_overlap():
    assert answer_f1("The model, A!", "model") == 1.0
    assert answer_f1("red blue", "red green") == 0.5
    assert answer_f1("", "some answer") == 0.0


def test_paired_interval_is_deterministic_and_respects_pair_differences():
    result = paired_interval([0.0, 0.5, -0.5], seed=12, samples=100)
    assert result == paired_interval([0.0, 0.5, -0.5], seed=12, samples=100)
    assert result["mean"] == 0.0
    with pytest.raises(ValueError):
        paired_interval([])
