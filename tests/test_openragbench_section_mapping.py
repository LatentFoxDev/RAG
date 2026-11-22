from scripts.prepare_openragbench_section_pages import shingles, tokens


def test_section_mapping_uses_literal_normalized_word_sequences():
    assert tokens("Ａ Foo\nﬁve!") == ["a", "foo", "five"]
    assert len(shingles("one two three four five six seven eight nine ten")) == 3
    assert len(shingles("one two")) == 0
    assert not shingles("one two 2022 four five six seven eight")
    assert not shingles("one two et al five six seven eight")
