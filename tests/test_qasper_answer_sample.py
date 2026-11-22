import json

import pytest

from research_agent.learning.qasper_answer_sample import eligible_questions, ordered, sample
from research_agent.learning.qasper_diagnose import digest


def paper(qid, *, disagreement=False):
    paragraph = "A supported result is reported here."
    answers = [
        dict(answer=dict(unanswerable=False, evidence=[paragraph], highlighted_evidence=["supported result"]))
    ]
    if disagreement:
        answers.append(dict(answer=dict(unanswerable=True, evidence=[], highlighted_evidence=[])))
    return dict(
        title="Paper",
        full_text=[dict(section_name="Results", paragraphs=[paragraph])],
        qas=[dict(question_id=qid, question="What result?", answers=answers)],
    )


def test_sample_eligibility_rejects_answerability_conflict():
    assert eligible_questions("p", paper("q")) == ["q"]
    assert eligible_questions("p", paper("q", disagreement=True)) == []
    assert ordered(["b", "a"], "unit") == ordered(["a", "b"], "unit")


def test_test_sample_excludes_previously_used_papers_and_is_stable(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    prior = {f"old{i}": paper(f"qold{i}") for i in range(20)}
    values = {
        "train": {"tr": paper("qtr")},
        "dev": {"de": paper("qde")},
        "test": {**prior, "new1": paper("newq1"), "new2": paper("newq2")},
    }
    manifest = {"splits": {}}
    for split, data in values.items():
        raw = json.dumps(data).encode()
        (source / f"qasper-{split}-v0.3.json").write_bytes(raw)
        manifest["splits"][split] = {"sha256": digest(raw)}
    (source / "manifest.json").write_text(json.dumps(manifest))
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({"sample": {"ids": list(prior)}}))
    one = sample(source, previous, tmp_path / "one", "test", 2)
    two = sample(source, previous, tmp_path / "two", "test", 2)
    assert one["papers"] == two["papers"]
    assert {x["paper_id"] for x in one["papers"]} == {"new1", "new2"}
    with pytest.raises(FileExistsError):
        sample(source, previous, tmp_path / "one", "test", 2)
