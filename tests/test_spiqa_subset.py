import io
import json
import zipfile

import pytest
from PIL import Image

from research_agent.learning import spiqa_ranges, spiqa_subset


def test_range_zip_member_checks_crc_and_rejects_unsafe_names(monkeypatch):
    image = io.BytesIO()
    Image.new("RGB", (3, 3), "blue").save(image, "PNG")
    raw = image.getvalue()
    packed = io.BytesIO()
    name = "SPIQA_train_val_Images/1234.5678v1/1234.5678v1-Figure1-1.png"
    with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, raw)
    payload = packed.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        info = archive.getinfo(name)
    monkeypatch.setattr(spiqa_ranges, "ARCHIVE_SIZE", len(payload))
    monkeypatch.setattr(spiqa_ranges, "fetch_range", lambda _session, start, end: payload[start:end + 1])
    assert spiqa_ranges.fetch_member(None, info) == raw
    info.CRC ^= 1
    with pytest.raises(ValueError, match="CRC"):
        spiqa_ranges.fetch_member(None, info)
    with pytest.raises(ValueError):
        spiqa_ranges.zip_member_name("..", "figure.png", prefix="SPIQA_train_val_Images")


def _paper(paper, question):
    figures = {f"{paper}-Figure{i}-1.png": {"caption": caption, "content_type": "figure", "figure_type": "plot"}
               for i, caption in enumerate(("red accuracy result", "blue loss result", "green baseline"), 1)}
    target = list(figures)[-1]
    return {"paper_id": paper, "all_figures": figures,
            "qa": [{"question": question, "reference": target, "answer": "must not enter model inputs"}]}


def test_plan_avoids_cross_dataset_papers_and_does_not_inject_gold(tmp_path, monkeypatch):
    monkeypatch.setattr(spiqa_subset, "TRAIN_PAPERS", 2)
    monkeypatch.setattr(spiqa_subset, "TRAIN_QUESTIONS_PER_PAPER", 1)
    monkeypatch.setattr(spiqa_subset, "EVAL_PAPERS", 1)
    monkeypatch.setattr(spiqa_subset, "CANDIDATE_COUNT", 1)
    metadata, qasper = tmp_path / "spiqa", tmp_path / "qasper"
    (metadata / "train_val").mkdir(parents=True)
    (metadata / "test-A").mkdir()
    qasper.mkdir()
    train = {p: _paper(p, f"red accuracy {p}") for p in ("1000.0001v1", "1000.0002v1", "1000.0003v1")}
    val = {"2000.0001v1": _paper("2000.0001v1", "red accuracy value")}
    test = {"3000.0001v1": _paper("3000.0001v1", "red accuracy score")}
    for path, value in ((metadata / "train_val/SPIQA_train.json", train),
                        (metadata / "train_val/SPIQA_val.json", val),
                        (metadata / "test-A/SPIQA_testA.json", test),
                        (qasper / "qasper-train-v0.3.json", {}),
                        (qasper / "qasper-dev-v0.3.json", {"1000.0001": {}}),
                        (qasper / "qasper-test-v0.3.json", {})):
        path.write_text(json.dumps(value), encoding="utf-8")
    rows, protocol = spiqa_subset.make_plan(metadata, qasper)
    assert len(rows["train"]) == 2
    assert all(row["paper_id"] != "1000.0001v1" for row in rows["train"])
    assert protocol["candidate_hit"]["test"] == 0
    assert rows["test"][0]["reference"] not in [item["figure"] for item in rows["test"][0]["candidates"]]
    assert all("answer" not in row for values in rows.values() for row in values)
