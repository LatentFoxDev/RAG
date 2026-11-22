import json

import pytest

from research_agent.learning.qasper_negative_mix import build


def records(kind):
    values = []
    for split, paper, count in (("train", "p1", 4), ("val", "p2", 1), ("test", "p3", 1)):
        for index in range(count):
            qid = f"{paper}-{index}"
            values.append(
                {
                    "query_id": qid,
                    "query": qid,
                    "split": split,
                    "positive": {"id": qid + "-pos", "text": "evidence", "metadata": {"paper_id": paper}},
                    "negative": {"id": qid + "-" + kind, "text": kind, "metadata": {"paper_id": paper}},
                    "metadata": {"paper_id": paper, "negative_kind": kind, "negative_is_unjudged": True},
                }
            )
    return values


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_mix_changes_only_half_the_training_negatives(tmp_path):
    random, hard = records("random"), records("hard")
    random_path, hard_path = tmp_path / "random.jsonl", tmp_path / "hard.jsonl"
    write(random_path, random)
    write(hard_path, hard)
    output = tmp_path / "mixed"
    report = build(random_path, hard_path, output)
    mixed = [json.loads(line) for line in (output / "mixed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["train_negative_counts"] == {"random": 2, "hard": 2}
    assert [row for row in mixed if row["split"] != "train"] == [
        row for row in random if row["split"] != "train"
    ]
    assert all(
        a["positive"] == b["positive"] and a["query_id"] == b["query_id"]
        for a, b in zip(random, mixed, strict=True)
    )
    with pytest.raises(FileExistsError):
        build(random_path, hard_path, output)


def test_mix_rejects_unmatched_positive_and_paper_leakage(tmp_path):
    random, hard = records("random"), records("hard")
    random_path, hard_path = tmp_path / "random.jsonl", tmp_path / "hard.jsonl"
    hard[0]["positive"]["text"] = "altered"
    write(random_path, random)
    write(hard_path, hard)
    with pytest.raises(ValueError, match="正例"):
        build(random_path, hard_path, tmp_path / "bad")
