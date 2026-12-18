import copy

import pymupdf
import pytest

from scripts.local_vlm_named_pages import original_index, page_membership, view_membership


@pytest.fixture
def original_paper():
    digest = "a" * 64
    with pymupdf.open() as pdf:
        for i in range(4):
            page = pdf.new_page()
            if i != 3:
                page.insert_text((60, 120), "This is a fictional document created only for a unit test.")
            if i == 0:
                page.insert_text((60, 160), "Figure 3:")
                page.insert_text((113, 160), "Height of a test bar.")
            if i == 2:
                page.insert_text((60, 160), "The data in Figure 3 also support this finding.")
        return digest, {digest: original_index(pdf, digest)}


def question(digest, pages, text="Using Figure 3, which bar is tallest?"):
    return {
        "question": text,
        "sources": [
            {
                "source_id": f"P{i}",
                "kind": "page_image",
                "pdf_sha256": digest,
                "page_number": n,
                "image_sha256": f"{n:064x}",
            }
            for i, n in enumerate(pages, 1)
        ],
    }


def test_original_caption_links_only_to_a_supplied_page(original_paper):
    digest, index = original_paper
    present, absent = question(digest, [2, 1]), question(digest, [2])
    assert index[digest]["labels"]["figure 3"] == [1]
    assert view_membership(present, page_membership(present, index)) == {
        "requested": "figure 3",
        "status": "printed_in_supplied_pages",
        "supplied_evidence_ids": ["P2.I"],
    }
    assert (
        view_membership(absent, page_membership(absent, index))["status"] == "printed_outside_supplied_pages"
    )


@pytest.mark.parametrize("pages", [[3], [4], [1, 1], [6]])
def test_ambiguous_or_unreadable_pages_cannot_certify_absence(original_paper, pages):
    digest, index = original_paper
    assert page_membership(question(digest, pages), index) is None


@pytest.mark.parametrize(
    "text",
    [
        "What is the tallest bar?",
        "Using Figures 3 and 4, compare heights.",
        "Using Figure 3(a), which bar is tallest?",
    ],
)
def test_original_unanchored_or_multi_panel_question_remains_unchanged(original_paper, text):
    digest, index = original_paper
    assert page_membership(question(digest, [2], text), index) is None


def test_proof_cannot_be_reused_after_candidate_or_question_changes(original_paper):
    digest, index = original_paper
    original = question(digest, [2])
    proof = page_membership(original, index)
    for changed in (
        question(digest, [1]),
        question("f" * 64, [2]),
        question(digest, [2], "Using Table 1, how many?"),
    ):
        with pytest.raises(ValueError):
            view_membership(changed, proof)
    duplicate = copy.deepcopy(original)
    duplicate["sources"] *= 2
    assert page_membership(duplicate, index) is None
