from research_agent.learning.openragbench_sample import base_id, candidates, order


def test_selection_is_deterministic_and_excludes_known_papers():
    data = {
        "queries": {
            "t": {"query": "text question", "source": "text"},
            "v": {"query": "figure question", "source": "text-image"},
            "t2": {"query": "text question", "source": "text"},
            "v2": {"query": "figure question", "source": "text-table"},
        },
        "answers": {qid: "answer" for qid in ("t", "v", "t2", "v2")},
        "qrels": {
            "t": {"doc_id": "2401.00001v1"},
            "v": {"doc_id": "2401.00001v1"},
            "t2": {"doc_id": "2401.00002v2"},
            "v2": {"doc_id": "2401.00002v2"},
        },
        "pdf_urls": {
            pid: "https://arxiv.org/pdf/" + pid for pid in ("2401.00001v1", "2401.00002v2", "2401.00003v1")
        },
    }
    first = candidates(data, {"2401.00002"})
    assert first == (["2401.00001v1"], ["2401.00003v1"])
    assert candidates(data, {"2401.00002"}) == first
    assert base_id("2401.00001v3") == "2401.00001"
    assert order(["a", "b", "c"], "q") == order(["c", "b", "a"], "q")
