import json

from research_agent.learning import qasper_domain_data as module


def test_matched_variants_use_paper_disjoint_splits_and_skip_adjacent_weak_negatives(tmp_path, monkeypatch):
    papers = {split: [] for split in ("train", "val", "test")}
    for i in range(1000):
        paper = f"paper{i}"
        bucket = module.split_for_paper(paper)
        if len(papers[bucket]) < (5 if bucket == "train" else 1):
            papers[bucket].append(paper)
        if len(papers["train"]) == 5 and papers["val"] and papers["test"]:
            break
    protected = papers["train"].pop()
    corpus, queries, paragraphs, original = {}, [], {}, {}
    for paper in [*papers["train"], *papers["val"], *papers["test"], protected]:
        paragraphs[paper] = {}
        ids = []
        for index in (0, 1, 3, 4):
            pid = f"{paper}:s0:p{index}"
            text = f"{paper} evidence" if index == 0 else f"{paper} unrelated {index}"
            chunk = {
                "id": f"{pid}:c0",
                "paragraph_id": pid,
                "document_id": paper,
                "start": 0,
                "end": len(text),
                "text": text,
                "title": paper,
            }
            corpus[chunk["id"]] = chunk
            paragraphs[paper][pid] = text
            ids.append(chunk["id"])
        qid = f"question-{paper}"
        refs = [{"annotation_index": 0, "paragraph_alternatives": [[f"{paper}:s0:p0"]]}]
        queries.append(
            {
                "query_id": qid,
                "paper_id": paper,
                "question": f"what {paper}?",
                "eligible_for_primary_summary": True,
                "reference_sets": refs,
                "candidates": [{"chunk_id": item} for item in ids],
            }
        )
        original[paper] = {
            "qas": [
                {"question_id": qid, "answers": [{"answer": {"highlighted_evidence": [f"{paper} evidence"]}}]}
            ]
        }
    monkeypatch.setattr(
        module,
        "load_bundle",
        lambda *_: ({"split": "train", "dataset_sha256": "fixture"}, corpus, queries, paragraphs),
    )
    dataset, spiqa, out = tmp_path / "qasper", tmp_path / "spiqa", tmp_path / "out"
    dataset.mkdir()
    (dataset / "qasper-train-v0.3.json").write_text(json.dumps(original), encoding="utf-8")
    (spiqa / "train_val").mkdir(parents=True)
    (spiqa / "test-A").mkdir()
    (spiqa / "train_val/SPIQA_val.json").write_text(json.dumps({protected + "v2": {}}), encoding="utf-8")
    (spiqa / "test-A/SPIQA_testA.json").write_text("{}", encoding="utf-8")
    manifest = module.build(tmp_path, dataset, spiqa, out)
    random_rows = [
        json.loads(line) for line in (out / "random.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    hard_rows = [json.loads(line) for line in (out / "hard.jsonl").read_text(encoding="utf-8").splitlines()]
    assert manifest["selected_queries"] == 6
    assert manifest["excluded"]["spiqa_validation_or_test_paper"] == 1
    for random_row, hard_row in zip(random_rows, hard_rows, strict=True):
        assert random_row["query_id"] == hard_row["query_id"]
        assert random_row["positive"] == hard_row["positive"]
        assert hard_row["negative"]["id"].endswith(":p3:c0")
        assert random_row["negative"]["id"].endswith(":p4:c0")
        assert (
            random_row["negative"]["metadata"]["paper_id"] == random_row["positive"]["metadata"]["paper_id"]
        )


def test_arxiv_version_normalization():
    assert module.canonical_paper(" 2101.12345v3 ") == "2101.12345"
