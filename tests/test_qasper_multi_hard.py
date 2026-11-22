from research_agent.learning.qasper_multi_hard import select_diverse


def test_selection_preserves_rank_and_removes_paragraph_and_text_duplicates():
    ranked = [(9, {'id': 'a', 'paragraph_id': 'p1', 'text': 'A passage'}),
              (8, {'id': 'b', 'paragraph_id': 'p1', 'text': 'Different'}),
              (7, {'id': 'c', 'paragraph_id': 'p2', 'text': 'A  passage'}),
              (6, {'id': 'd', 'paragraph_id': 'p3', 'text': 'Another'})]
    assert [item['id'] for _, item in select_diverse(ranked, 3)] == ['a', 'd']
