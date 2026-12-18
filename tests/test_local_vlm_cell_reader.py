import hashlib
import json

import pytest

from scripts.train_local_vlm import accelerate_gated_delta
from scripts.train_local_vlm_cell_reader import encode_cells, load_table_examples, output_for, selection_loss
from scripts.train_local_vlm_extractive_reader import bound_answer, encode_source, supervision


def test_only_supplied_rows_and_original_cells_can_be_selected(tmp_path):
    stored = "City\tMetric\nAlpha\t7.50\nHidden town\t94\nDelta\t4.0\n"
    sig = hashlib.sha256(stored.encode()).hexdigest()
    example = {"id": "test-item", "table": sig, "question": "What was reported for Alpha?", "rows": [1, 3]}
    blob = json.dumps({"tables": {sig: stored}, "cases": [example]}).encode()
    path = tmp_path / "input.json"
    path.write_bytes(blob)
    tables, [q] = load_table_examples(path, hashlib.sha256(blob).hexdigest(), training=False)

    def tokenizer(text, **_):
        assert "Hidden town" not in text and "94" not in text
        return {"input_ids": list(range(len(text))), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    for form in ("matrix", "labels"):
        ids, indices, coords = encode_cells(tokenizer, q, tables[sig], form)
        assert coords == [(1, 0), (1, 1), (3, 0), (3, 1)]
        assert indices[-1] == len(ids) - 1
        assert len(indices) == len(set(indices)) == len(coords) + 1
        out = output_for(q, tables[sig], coords[1], 2.0)
        assert out["value"] == "7.50" and out["quote"] == "Alpha\t7.50"
    with pytest.raises(ValueError, match="可见|给定原行"):
        output_for(q, tables[sig], (2, 1), 2.0)
    assert output_for(q, tables[sig], None, -1.0)["status"] == "insufficient"
    invalid = json.dumps({"tables": {sig: stored}, "cases": [{**q, "target": [1, 1]}]}).encode()
    path.write_bytes(invalid)
    with pytest.raises(ValueError, match="字段"):
        load_table_examples(path, hashlib.sha256(invalid).hexdigest(), training=False)


def test_row_column_loss_only_adds_visible_axis_supervision_for_positive_cells():
    torch = pytest.importorskip("torch")
    positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
    logits = torch.tensor([0.0, 0.4, -0.5, 0.8, -0.2], requires_grad=True)
    probs = logits.softmax(0)
    cell = selection_loss(logits, positions, [1, 1], "cell")
    with_axes = selection_loss(logits, positions, [1, 1], "row-column")
    expected = -probs[1].log() - 0.15 * ((probs[0] + probs[1]).log() + (probs[1] + probs[3]).log())
    torch.testing.assert_close(cell, -probs[1].log())
    torch.testing.assert_close(with_axes, expected)
    with_axes.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[1] < 0 and logits.grad[-1] > 0
    for objective in ("cell", "row-column"):
        torch.testing.assert_close(selection_loss(logits, positions, None, objective), -probs[-1].log())


def test_character_reader_can_return_an_exact_chinese_boundary_inside_a_merged_word():
    def tokenizer(seq, **_):
        return {"input_ids": [[3, 5] for _ in seq] if isinstance(seq, list) else [7]}

    text = "这段存档写着制造环氧树脂。"
    _, offsets = encode_source(tokenizer, "制造的产品是什么？", text, "characters")
    assert [pair for pair in offsets if pair] == [(i, i + 1) for i in range(len(text))]
    source = {"source_id": "T1", "kind": "chunk", "document_id": "sample", "chunk_id": "sample-line",
              "title": "测试", "locator": "第一句", "text": text}
    row = {"id": "test-span", "payload": {"sources": [source]}, "target": {"status": "answerable", "claims": [
        {"text": "环氧树脂", "references": [{"source_id": "T1", "quote": text}]}]}}
    selected, [(start, end)] = supervision(row, [offsets])
    answer, binding = bound_answer([source], selected, offsets[start][0], offsets[end][1])
    assert answer == row["target"] and text[binding["start"]:binding["end"]] == "环氧树脂"


def test_offline_inference_can_use_torch_without_the_optional_fla_kernel(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert accelerate_gated_delta(optional=True) is False
