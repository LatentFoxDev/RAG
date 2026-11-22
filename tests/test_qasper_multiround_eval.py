from research_agent.learning.qasper_diagnose import paper_chunks, reference_sets
from research_agent.learning.qasper_multiround_eval import choose_sample, score_selection
from research_agent.learning.qasper_multiround_fusion_ablation import (
    reserve_first_and_followup,
    sum_all_rounds,
)


def paper(number):
    paragraphs = [f"alpha evidence {number}", f"beta evidence {number}"]
    return {
        "title": f"paper {number}",
        "full_text": [{"section_name": "results", "paragraphs": paragraphs}],
        "qas": [
            {
                "question": "What are the findings?",
                "question_id": f"q{number}",
                "answers": [{"answer": {"unanswerable": False, "evidence": paragraphs}}],
            }
        ],
    }


def test_sample_is_deterministic_and_excludes_prior_papers():
    corpus = {f"p{number}": paper(number) for number in range(7)}
    first = choose_sample(corpus, 3)
    assert first == choose_sample(corpus, 3)
    second = choose_sample(corpus, 3, {item["paper_id"] for item in first})
    assert len(second) == 3
    assert {item["paper_id"] for item in first}.isdisjoint(item["paper_id"] for item in second)


def test_reference_coverage_is_scored_only_after_selection():
    data = paper(1)
    chunks, paragraphs = paper_chunks("p1", data, 900, 120)
    refs, _, conflict = reference_sets(data["qas"][0], paragraphs)
    assert not conflict
    by_id = {chunk["id"]: chunk for chunk in chunks}
    one = score_selection([{"chunk_id": chunks[0]["id"]}], by_id, refs, paragraphs)
    both = score_selection([{"chunk_id": chunk["id"]} for chunk in chunks], by_id, refs, paragraphs)
    assert not one["complete_annotated_set"] and one["best_reference_fraction"] == 0.5
    assert both["complete_annotated_set"] and both["best_reference_fraction"] == 1


def test_fusion_ablation_reserves_slots_without_duplicate_candidates():
    items = [{"id": f"x{number}"} for number in range(12)]
    rounds = [{"results": items[:8]}, {"results": items[4:12]}, {"results": items[4:12]}]
    summed = sum_all_rounds(rounds, 8)
    reserved = reserve_first_and_followup(rounds, 8)
    assert len(summed) == len(reserved) == 8
    assert len({item["id"] for item in reserved}) == 8
    assert [item["id"] for item in reserved[:4]] == [f"x{number}" for number in range(4)]
