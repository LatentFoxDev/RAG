import json

import pytest

from research_agent.learning.qasper_diagnose import digest, render_context, run_diagnostic
from research_agent.learning.qasper_rerank import run_comparison
from research_agent.learning.qasper_select import METHODS, run_selection, select_evidence


def chunk(cid, text, paragraph=None, start=0):
    return dict(
        id=cid,
        document_id="paper",
        title="Title",
        text=text,
        locator=cid,
        paragraph_id=paragraph or cid,
        start=start,
        end=start + len(text),
    )


def ranking(chunks, scores):
    return [dict(chunk_id=c["id"], score=s) for c, s in zip(chunks, scores, strict=True)]


def test_mmr_can_choose_complement_instead_of_repeated_text():
    chunks = [chunk("a", "alpha"), chunk("b", "alpha"), chunk("c", "different evidence"), chunk("d", "low")]
    scores = ranking(chunks, [1.0, 0.99, 0.8, 0.0])
    baseline = select_evidence(chunks, scores, "ce_top8", 2048, 2, len)
    diverse = select_evidence(chunks, scores, "lexical_mmr", 2048, 2, len)
    assert baseline["selected_ids"] == ["a", "b"]
    assert diverse["selected_ids"] == ["a", "c"]


def test_paragraph_bundle_preserves_available_siblings_without_adding_missing_text():
    chunks = [chunk("a", "start", "p", 0), chunk("b", "other", "q"), chunk("c", "tail", "p", 10)]
    scores = ranking(chunks, [1.0, 0.9, 0.1])
    result = select_evidence(chunks, scores, "paragraph_bundle", 2048, 2, len)
    assert result["selected_ids"] == ["a", "c"]
    assert result["context_budget_units_used"] == len(render_context([chunks[0], chunks[2]]))
    assert "missing" not in result["selected_ids"]


@pytest.mark.parametrize("method", METHODS)
def test_limits_sources_and_exact_rendered_cost(method):
    chunks = [chunk("a", "alpha"), chunk("b", "beta"), chunk("c", "gamma")]
    scores = ranking(chunks, [3.0, 2.0, 1.0])
    budget = len(render_context(chunks[:1]))
    result = select_evidence(chunks, scores, method, budget, 2, len)
    selected = [next(c for c in chunks if c["id"] == cid) for cid in result["selected_ids"]]
    assert len(selected) <= 2
    assert result["context_budget_units_used"] == len(render_context(selected)) <= budget
    assert len(set(result["selected_ids"])) == len(selected)
    assert select_evidence(chunks, scores, method, 1, 2, len)["selected_ids"] == []


def test_bundle_does_not_silently_split_when_it_cannot_fit():
    chunks = [chunk("a", "alpha", "p"), chunk("b", "beta", "p", 6), chunk("c", "gamma", "q")]
    result = select_evidence(chunks, ranking(chunks, [3.0, 2.0, 1.0]), "paragraph_bundle", 2048, 1, len)
    assert result["selected_ids"] == ["c"]


@pytest.mark.parametrize("method", METHODS)
def test_empty_candidates_are_valid(method):
    assert select_evidence([], [], method, 2048, 8, len)["selected_ids"] == []


def test_duplicate_extra_and_nonfinite_scores_are_rejected():
    chunks = [chunk("a", "alpha"), chunk("b", "beta")]
    for scores in (
        [dict(chunk_id="a", score=1.0)] * 2,
        [dict(chunk_id="a", score=1.0), dict(chunk_id="x", score=0.0)],
        ranking(chunks, [float("nan"), 0.0]),
    ):
        with pytest.raises(ValueError):
            select_evidence(chunks, scores, "lexical_mmr", 2048, 8, len)


def test_equal_score_ties_are_deterministic():
    chunks = [chunk("a", "alpha"), chunk("b", "beta")]
    scores = ranking(chunks, [1.0, 1.0])
    for method in METHODS:
        assert select_evidence(chunks, scores, method, 2048, 1, len)["selected_ids"] == ["a"]


def test_end_to_end_fixed_baseline_and_no_overwrite(tmp_path):
    class Tokenizer:
        identity = {"test_only": True}
        count = staticmethod(len)

        def annotate(self, c):
            c.update(embedding_would_truncate=False, embedding_visible_end=c["end"])

    source, bundle, rerank, out = (tmp_path / name for name in ("source", "bundle", "rerank", "selection"))
    source.mkdir()
    data = {
        "p": dict(
            title="Paper",
            full_text=[dict(section_name="Results", paragraphs=["alpha evidence", "alpha extra"])],
            qas=[
                dict(
                    question_id="q",
                    question="alpha",
                    answers=[
                        dict(
                            answer=dict(
                                unanswerable=False,
                                evidence=["alpha evidence"],
                                highlighted_evidence=["alpha evidence"],
                            )
                        )
                    ],
                )
            ],
        )
    }
    raw = json.dumps(data).encode()
    (source / "qasper-dev-v0.3.json").write_bytes(raw)
    (source / "manifest.json").write_text(json.dumps({"splits": {"dev": {"sha256": digest(raw)}}}))
    tokenizer = Tokenizer()
    run_diagnostic(source, bundle, tokenizer)
    run_comparison(
        bundle,
        source,
        rerank,
        tokenizer,
        lambda q, chunks: [{**c, "score": float("evidence" in c["text"])} for c in chunks],
        {"mock": True},
    )
    result = run_selection(bundle, source, rerank, out, tokenizer)
    assert result["questions"] == 1
    assert set(result["comparisons"]) == {"1024", "2048"}
    for group in result["comparisons"].values():
        for method, value in group.items():
            assert value["paragraph"]["methods"][method]["complete_context_count"] == 1
    with pytest.raises(FileExistsError):
        run_selection(bundle, source, rerank, out, tokenizer)
