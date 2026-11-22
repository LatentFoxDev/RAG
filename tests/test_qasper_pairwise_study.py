import pytest

from research_agent.learning.data import Example
from research_agent.learning.qasper_pairwise_study import paired_rows


def test_pairing_keeps_question_and_positive_negative_together():
    rows = [
        Example(
            query="q",
            text="negative",
            title="paper",
            label=0,
            id="n",
            query_id="qid",
            metadata={"paper_id": "p"},
        ),
        Example(
            query="q",
            text="positive",
            title="paper",
            label=1,
            id="p",
            query_id="qid",
            metadata={"paper_id": "p"},
        ),
    ]
    assert paired_rows(rows) == [
        {"query": "q", "positive": "paper\npositive", "negative": "paper\nnegative", "label": 1.0}
    ]
    with pytest.raises(ValueError, match="恰有"):
        paired_rows(rows[:1])


def test_pairing_rejects_cross_paper_examples():
    rows = [
        Example(query="q", text="one", label=0, id="n", query_id="qid", metadata={"paper_id": "p"}),
        Example(query="q", text="two", label=1, id="p", query_id="qid", metadata={"paper_id": "other"}),
    ]
    with pytest.raises(ValueError, match="论文"):
        paired_rows(rows)
