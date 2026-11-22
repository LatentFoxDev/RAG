from research_agent.learning.qasper_answer_invariance_audit import compare


def test_same_context_does_not_hide_generation_or_judging_variation():
    row = {
        "arms": {
            "independent": {"candidate_ids": ["a", "b"], "selected": [{"id": "a"}]},
            "fusion": {"candidate_ids": ["b", "a"], "selected": [{"id": "a"}]},
        }
    }
    a = {"input_sha256": "same", "parsed": {"answer": "yes"}, "system_fingerprint": "v"}
    b = {"input_sha256": "same", "parsed": {"answer": "no"}, "system_fingerprint": "v"}
    ja = {"parsed": {"answer_correctness": "correct", "citation_support": "supported"}}
    jb = {"parsed": {"answer_correctness": "incorrect", "citation_support": "partial"}}
    result = compare(row, a, b, ja, jb)
    assert result["same_candidate_order"] is False
    assert result["same_candidate_set"] and result["same_selected_order"] and result["same_request_hash"]
    assert result["same_answer_text"] is False
    assert result["judge_correctness_disagrees"] and result["judge_support_disagrees"]
