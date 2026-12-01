from research_agent.learning.qasper_negative_visibility import visible


class Encoding(dict):
    def sequence_ids(self):
        return [None, 0, 1, None]


class Tokenizer:
    def __call__(self, query, doc, truncation, **kwargs):
        if not truncation:
            return {"input_ids": list(range(6))}
        return Encoding(input_ids=[0, 1, 2, 3], offset_mapping=[(0, 0), (0, 1), (2, 5), (0, 0)])


def test_visibility_measures_document_body_and_truncation():
    result = visible(Tokenizer(), "q", {"title": "T", "text": "abc def"}, 4)
    assert result["truncated"]
    assert result["visible_nonspace_characters"] == 3
    assert result["nonspace_characters"] == 6
    assert result["visible_fraction"] == 0.5
