import json
from copy import deepcopy

import pytest

from research_agent.learning.annotation import export_sheet, merge_sheet
from research_agent.learning.corpus import load_corpus_dataset


@pytest.fixture
def source(tmp_path):
    p = tmp_path / "source"
    p.mkdir()
    corpus = [
        {
            "id": "a",
            "document_id": "d1",
            "title": "BM25",
            "text": "BM25 sparse ranking alpha",
            "locator": "页1",
        },
        {
            "id": "b",
            "document_id": "d2",
            "title": "BM25",
            "text": "BM25 sparse ranking beta",
            "locator": "页2",
        },
        {"id": "c", "document_id": "d3", "title": "Other", "text": "semantic vectors", "locator": "页3"},
    ]
    queries = [{"query_id": "q1", "query": "BM25 sparse", "split": "train"}]
    qrels = [{"query_id": "q1", "chunk_id": "a", "label": 2}]
    for name, rows in (("corpus.jsonl", corpus), ("queries.jsonl", queries), ("qrels.jsonl", qrels)):
        (p / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
    (p / "dataset.json").write_text('{"kind":"toy"}', encoding="utf-8")
    return p


def prepare(source, tmp_path):
    sheet = tmp_path / "sheet.json"
    export_sheet(source, sheet, split="train", limit=10)
    data = json.loads(sheet.read_text(encoding="utf-8"))
    return sheet, data


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_export_and_merge_preserve_original_and_unknown(source, tmp_path):
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    sheet, data = prepare(source, tmp_path)
    assert {r["chunk_id"] for r in data["candidates"]} == {"a", "b"}
    assert {r["chunk_id"]: r["label"] for r in data["candidates"]} == {"a": 2.0, "b": None}
    output = tmp_path / "merged"
    result = merge_sheet(source, sheet, output)
    assert result["unknown_candidates"] == 1
    assert load_corpus_dataset(output).judgments["q1"] == {"a": 2.0, "b": None}
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    with pytest.raises(ValueError, match="已存在"):
        merge_sheet(source, sheet, output)
    with pytest.raises(FileExistsError):
        export_sheet(source, sheet, split="train", limit=10)


def test_human_can_label_unknown_but_not_overwrite_existing(source, tmp_path):
    sheet, data = prepare(source, tmp_path)
    next(r for r in data["candidates"] if r["chunk_id"] == "b")["label"] = 0
    save(sheet, data)
    merge_sheet(source, sheet, tmp_path / "labeled")
    assert load_corpus_dataset(tmp_path / "labeled").judgments["q1"] == {"a": 2.0, "b": 0.0}
    next(r for r in data["candidates"] if r["chunk_id"] == "a")["label"] = 0
    save(sheet, data)
    with pytest.raises(ValueError, match="已有非空标签"):
        merge_sheet(source, sheet, tmp_path / "conflict")


@pytest.mark.parametrize("mutation", ["duplicate", "remove", "text", "rank", "false", "negative", "missing"])
def test_reject_tampered_candidates_or_invalid_label(source, tmp_path, mutation):
    sheet, data = prepare(source, tmp_path)
    if mutation == "duplicate":
        data["candidates"][1] = deepcopy(data["candidates"][0])
    elif mutation == "remove":
        data["candidates"].pop()
    elif mutation == "text":
        data["candidates"][0]["text"] += "fake"
    elif mutation == "rank":
        data["candidates"][0]["rank"] = 100
    elif mutation == "false":
        data["candidates"][0]["label"] = False
    elif mutation == "negative":
        data["candidates"][0]["label"] = -1
    else:
        del data["candidates"][0]["label"]
    save(sheet, data)
    with pytest.raises(ValueError):
        merge_sheet(source, sheet, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rejects_source_change(source, tmp_path):
    sheet, _ = prepare(source, tmp_path)
    p = source / "corpus.jsonl"
    p.write_text(
        p.read_text(encoding="utf-8").replace("sparse ranking beta", "sparse ranking changed"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="数据集已变化"):
        merge_sheet(source, sheet, tmp_path / "out")


def test_new_positive_cannot_create_cross_split_source_leak(source, tmp_path):
    path = source / "queries.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"query_id": "q2", "query": "other vectors", "split": "test", "source_groups": ["d2"]})
            + "\n"
        )
    sheet, data = prepare(source, tmp_path)
    next(r for r in data["candidates"] if r["chunk_id"] == "b")["label"] = 1
    save(sheet, data)
    with pytest.raises(ValueError, match="泄漏"):
        merge_sheet(source, sheet, tmp_path / "leak")
    assert not (tmp_path / "leak").exists()


def test_concurrent_output_creation_is_never_replaced(source, tmp_path, monkeypatch):
    sheet, _ = prepare(source, tmp_path)
    output = tmp_path / "raced-output"
    real_mkdir = type(output).mkdir

    def raced_mkdir(path, *args, **kwargs):
        if path == output:
            real_mkdir(path)
            (path / "other-user-file").write_text("keep", encoding="utf-8")
        return real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(type(output), "mkdir", raced_mkdir)
    with pytest.raises(ValueError, match="已存在"):
        merge_sheet(source, sheet, output)
    assert (output / "other-user-file").read_text(encoding="utf-8") == "keep"
    assert sorted(p.name for p in output.iterdir()) == ["other-user-file"]


def test_partial_write_failure_keeps_output_for_review(source, tmp_path, monkeypatch):
    sheet, _ = prepare(source, tmp_path)
    output = tmp_path / "partial"
    real_copy = __import__("shutil").copyfileobj

    def failed_copy(src, dst, *args, **kwargs):
        if dst.name.endswith("queries.jsonl"):
            raise OSError("simulated disk failure")
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr("research_agent.learning.annotation.shutil.copyfileobj", failed_copy)
    with pytest.raises(ValueError, match="可能不完整"):
        merge_sheet(source, sheet, output)
    assert output.is_dir()
    assert (output / "corpus.jsonl").is_file()
    assert not (output / "qrels.jsonl").exists()
    assert load_corpus_dataset(source).judgments["q1"] == {"a": 2.0}
