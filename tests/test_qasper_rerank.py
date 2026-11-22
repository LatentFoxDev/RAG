import json

import pytest

from research_agent.learning.qasper_diagnose import digest, run_diagnostic
from research_agent.learning.qasper_rerank import (
    load_bundle,
    paired_summary,
    read_json,
    run_comparison,
    validate_ranking,
)


class Tokenizer:
    identity = {"test_only_character_counter": True}
    count = staticmethod(len)

    def annotate(self, chunk):
        chunk.update(embedding_would_truncate=False, embedding_visible_end=chunk["end"])


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    data = {}
    for i in range(2):
        data[str(i)] = dict(
            title="Paper",
            full_text=[dict(section_name="Findings", paragraphs=["alpha alpha", "alpha beta"])],
            qas=[
                dict(
                    question_id=f"q{i}",
                    question="alpha",
                    answers=[dict(answer=dict(unanswerable=False, evidence=["alpha beta"]))],
                )
            ],
        )
    raw = json.dumps(data).encode()
    (source / "qasper-dev-v0.3.json").write_bytes(raw)
    (source / "manifest.json").write_text(json.dumps({"splits": {"dev": {"sha256": digest(raw)}}}))
    frozen = tmp_path / "bundle"
    run_diagnostic(source, frozen, Tokenizer(), candidate_limit=2, top_k=1)
    return frozen, source


def scorer(question, chunks):
    assert question == "alpha"
    # The inference boundary must contain no answer, reference or oracle fields.
    assert all(set(c) == {"id", "document_id", "title", "text", "locator"} for c in chunks)
    return [{**c, "score": float("beta" in c["text"])} for c in chunks]


def test_fixed_candidate_comparison_reports_wins_and_preserves_inputs(bundle, tmp_path):
    frozen, source = bundle
    original = (frozen / "queries.jsonl").read_bytes()
    report = run_comparison(frozen, source, tmp_path / "run", Tokenizer(), scorer, {"mock": True})
    assert report["questions"] == report["primary_questions"] == 2
    assert report["methods"]["cross_encoder"]["complete_context_count"] == 2
    assert report["transitions"]["improved"] == 2
    assert (frozen / "queries.jsonl").read_bytes() == original
    assert (tmp_path / "run" / "summary.json").exists()


def test_resume_reuses_only_matching_completed_queries(bundle, tmp_path):
    frozen, source = bundle
    calls = []

    def interrupted(q, chunks):
        calls.append(q)
        if len(calls) == 2:
            raise RuntimeError("deliberate interruption")
        return scorer(q, chunks)

    output = tmp_path / "resume"
    with pytest.raises(RuntimeError, match="interruption"):
        run_comparison(frozen, source, output, Tokenizer(), interrupted, {"mock": True})
    assert len(list((output / "scores").glob("*.json"))) == 1
    assert not (output / "summary.json").exists()
    with pytest.raises(ValueError, match="续跑配置"):
        run_comparison(frozen, source, output, Tokenizer(), scorer, {"mock": False}, resume=True)
    report = run_comparison(frozen, source, output, Tokenizer(), scorer, {"mock": True}, resume=True)
    assert report["reused_queries"] == 1
    with pytest.raises(ValueError, match="已完成"):
        run_comparison(frozen, source, output, Tokenizer(), scorer, {"mock": True}, resume=True)


def test_changed_tokenizer_refused_before_inference(bundle, tmp_path):
    frozen, source = bundle
    tokenizer = Tokenizer()
    tokenizer.identity = {"wrong": True}
    with pytest.raises(ValueError, match="tokenizer"):
        run_comparison(frozen, source, tmp_path / "run", tokenizer, None, {})
    assert not (tmp_path / "run").exists()


def test_corrupted_frozen_input_is_rejected(bundle):
    frozen, source = bundle
    with (frozen / "queries.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="指纹"):
        load_bundle(frozen, source)


def test_test_split_is_never_loaded(bundle):
    frozen, source = bundle
    summary = read_json(frozen / "summary.json")
    summary["split"] = "test"
    (frozen / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="train/dev"):
        load_bundle(frozen, source)


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "nan", "source", "extra"])
def test_reranker_cannot_change_pool_or_evidence(mutation):
    chunks = [dict(id=x, document_id="p", title="T", text="original", locator="paragraph") for x in "ab"]
    ranked = [{**c, "score": 0.5} for c in chunks]
    if mutation == "duplicate":
        ranked[1] = ranked[0]
    elif mutation == "missing":
        ranked.pop()
    elif mutation == "nan":
        ranked[0]["score"] = float("nan")
    elif mutation == "source":
        ranked[0]["text"] = "rewritten"
    else:
        ranked[0]["id"] = "outside"
    with pytest.raises(ValueError):
        validate_ranking(ranked, chunks)


def test_equal_scores_have_stable_id_tie_break():
    chunks = [dict(id=x, document_id="p", title="T", text="original", locator="paragraph") for x in "ba"]
    ranked = [{**c, "score": 1.0} for c in chunks]
    assert [r["chunk_id"] for r in validate_ranking(ranked, chunks)] == ["a", "b"]


def test_bootstrap_paper_macro_is_not_question_macro():
    def row(pid, before, after):
        def result(flag):
            return dict(
                context=dict(complete_any=flag, best_reference_fraction=float(flag)),
                context_budget_units_used=10,
            )

        return dict(
            paper_id=pid, eligible_for_primary_summary=True, bm25=result(before), cross_encoder=result(after)
        )

    rows = [row("many", False, True) for _ in range(9)] + [row("one", True, False)]
    summary = paired_summary(rows, samples=100)
    assert summary["transitions"]["improved"] == 9
    assert summary["transitions"]["regressed"] == 1
    assert summary["paper_macro_paired_bootstrap"]["mean_difference"] == 0
    assert summary["methods"]["cross_encoder"]["complete_context_rate"] == 0.9
