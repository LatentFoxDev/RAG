from research_agent.learning.qasper_candidate_diff import covered_distinct_targets, evidence_overlap


def test_highlight_overlap_is_not_treated_as_generic_relevance():
    paragraphs = {"p": "aaaa important evidence zzzz", "q": "important evidence"}
    start = paragraphs["p"].index("important")
    end = start + len("important evidence")
    refs = [
        dict(
            annotation_index=0,
            targets=[
                dict(text="important evidence", locations=[dict(paragraph_id="p", start=start, end=end)])
            ],
        )
    ]
    full = dict(paragraph_id="p", start=start, end=end)
    partial = dict(paragraph_id="p", start=start, end=start + len("important"))
    same_para = dict(paragraph_id="p", start=0, end=4)
    unjudged = dict(paragraph_id="q", start=0, end=len(paragraphs["q"]))
    assert evidence_overlap(full, refs, paragraphs)["category"] == "covers_full_marked_highlight"
    assert evidence_overlap(partial, refs, paragraphs)["category"] == "overlaps_marked_highlight_partially"
    assert (
        evidence_overlap(same_para, refs, paragraphs)["category"]
        == "marked_paragraph_without_highlight_overlap"
    )
    assert evidence_overlap(unjudged, refs, paragraphs)["category"] == "no_mapped_highlight_overlap_unjudged"


def test_whitespace_only_intersection_does_not_count_as_highlight_overlap():
    paragraphs = {"p": "a   b"}
    refs = [
        dict(
            annotation_index=0, targets=[dict(text="a b", locations=[dict(paragraph_id="p", start=0, end=5)])]
        )
    ]
    chunk = dict(paragraph_id="p", start=1, end=4)
    assert (
        evidence_overlap(chunk, refs, paragraphs)["category"] == "marked_paragraph_without_highlight_overlap"
    )


def test_distinct_alternative_targets_survive_a_complete_other_reference():
    paragraphs = {"p": "alpha", "q": "beta"}
    refs = [
        dict(
            annotation_index=0,
            targets=[dict(text="alpha", locations=[dict(paragraph_id="p", start=0, end=5)])],
        ),
        dict(
            annotation_index=1,
            targets=[
                dict(text="alpha", locations=[dict(paragraph_id="p", start=0, end=5)]),
                dict(text="beta", locations=[dict(paragraph_id="q", start=0, end=4)]),
            ],
        ),
    ]
    base = [dict(paragraph_id="p", start=0, end=5)]
    extra = base + [dict(paragraph_id="q", start=0, end=4)]
    assert covered_distinct_targets(refs, base, paragraphs) == {"alpha"}
    assert covered_distinct_targets(refs, extra, paragraphs) == {"alpha", "beta"}
