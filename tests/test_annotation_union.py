import hashlib
import json
import subprocess
import sys

import pytest

from research_agent.learning.annotation import export_sheet, merge_sheet
from research_agent.learning.corpus import load_corpus_dataset


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    chunks = [
        {"id": "lex", "document_id": "one", "title": "Paper", "text": "quantum methods", "locator": "page 1"},
        {"id": "vec", "document_id": "two", "title": "Paper", "text": "other topic", "locator": "page 2"},
    ]
    queries = [{"query_id": "q", "query": "quantum", "split": "train"}]
    qrels = [{"query_id": "q", "chunk_id": "lex", "label": 1}]
    for name, rows in (("corpus.jsonl", chunks), ("queries.jsonl", queries), ("qrels.jsonl", qrels)):
        (root / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def key(s):
        return hashlib.sha256(s.encode()).hexdigest()

    bundle = tmp_path / "recorded.json"
    write_json(
        bundle,
        {
            "kind": "test_fixture",
            "endpoint": "http://local.invalid/v1/embeddings",
            "model": "test-v1",
            "vectors": {
                key("quantum"): [1, 0],
                key("Paper\nquantum methods"): [-1, 0],
                key("Paper\nother topic"): [1, 0],
            },
        },
    )
    return root, bundle


def test_union_preserves_candidates_ranks_unknown_and_original_dataset(source, tmp_path):
    root, bundle = source
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    sheet = tmp_path / "sheet.json"
    export_sheet(root, sheet, split="train", limit=1, bundle=bundle)
    data = json.loads(sheet.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["embedding_provenance"]["kind"] == "test_fixture"
    rows = {r["chunk_id"]: r for r in data["candidates"]}
    assert set(rows) == {"lex", "vec"}  # union, not a fused top-1 truncation
    assert (rows["lex"]["bm25_rank"], rows["lex"]["semantic_rank"]) == (1, None)
    assert (rows["vec"]["bm25_rank"], rows["vec"]["semantic_rank"]) == (None, 1)
    assert rows["vec"]["label"] is None
    rows["vec"]["label"] = 0
    write_json(sheet, data)
    output = tmp_path / "new"
    merge_sheet(root, sheet, output, bundle=bundle)
    assert load_corpus_dataset(output).judgments["q"] == {"lex": 1.0, "vec": 0.0}
    manifest = json.loads((output / "annotation-manifest.json").read_text(encoding="utf-8"))
    assert manifest["embedding_provenance"] == data["embedding_provenance"]
    assert manifest["annotation_sheet_sha256"]
    assert "vectors" not in manifest
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize("mutation", ["changed_bundle", "wrong_model", "changed_rank", "missing_bundle"])
def test_union_rejects_changed_provenance_or_evidence(source, tmp_path, mutation):
    root, bundle = source
    sheet = tmp_path / "sheet.json"
    export_sheet(root, sheet, split="train", limit=1, bundle=bundle)
    payload = json.loads(sheet.read_text(encoding="utf-8"))
    if mutation in {"changed_bundle", "wrong_model"}:
        data = json.loads(bundle.read_text(encoding="utf-8"))
        if mutation == "wrong_model":
            data["model"] = "another-model"
        else:
            key = next(iter(data["vectors"]))
            data["vectors"][key] = [0.8, 0.2]
        write_json(bundle, data)
    if mutation == "changed_rank":
        payload["candidates"][0]["semantic_rank"] = 42
        write_json(sheet, payload)
    with pytest.raises(ValueError):
        merge_sheet(root, sheet, tmp_path / "out", bundle=None if mutation == "missing_bundle" else bundle)
    assert not (tmp_path / "out").exists()


def test_union_rejects_missing_recorded_vectors_without_writing(source, tmp_path):
    root, bundle = source
    data = json.loads(bundle.read_text(encoding="utf-8"))
    data["vectors"].pop(next(iter(data["vectors"])))
    write_json(bundle, data)
    with pytest.raises(RuntimeError, match="缺少"):
        export_sheet(root, tmp_path / "sheet.json", split="train", limit=1, bundle=bundle)
    assert not (tmp_path / "sheet.json").exists()


def test_bm25_sheet_rejects_unexpected_bundle(source, tmp_path):
    root, bundle = source
    sheet = tmp_path / "sheet.json"
    export_sheet(root, sheet, split="train", limit=1)
    with pytest.raises(ValueError, match="不可指定"):
        merge_sheet(root, sheet, tmp_path / "out", bundle=bundle)


def test_cli_can_export_and_merge_same_recorded_bundle(source, tmp_path):
    root, bundle = source
    sheet = tmp_path / "sheet.json"
    out = tmp_path / "new"
    base = [sys.executable, "-m", "research_agent.learning.annotation"]
    subprocess.run(
        [
            *base,
            "export",
            "--dataset",
            str(root),
            "--output",
            str(sheet),
            "--split",
            "train",
            "--limit",
            "1",
            "--embedding-bundle",
            str(bundle),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            *base,
            "merge",
            "--dataset",
            str(root),
            "--sheet",
            str(sheet),
            "--output",
            str(out),
            "--embedding-bundle",
            str(bundle),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert load_corpus_dataset(out).judgments["q"] == {"lex": 1.0, "vec": None}
