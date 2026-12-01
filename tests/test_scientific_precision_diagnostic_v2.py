"""Pure checks for precision experiment sampling and score tie detection."""

import hashlib
import json
from argparse import Namespace
from copy import deepcopy
from io import BytesIO

import pytest
from PIL import Image

from research_agent.learning import scientific_precision_diagnostic_v2 as precision
from research_agent.learning.scientific_precision_diagnostic_v2 import sample_questions, score_statistics


def test_sample_depends_only_on_id_not_order():
    ids = list(range(215))
    sample = sample_questions(ids)
    assert len(sample) == len(set(sample)) == 48
    assert sample == sample_questions(reversed(ids))
    with pytest.raises(ValueError):
        sample_questions([1, 1], 1)


def test_ties_and_cutoff_are_computed_on_exact_40_scores():
    tied = score_statistics([0.5] * 40)
    assert tied == {
        "unique_scores": 1,
        "duplicate_scores": 39,
        "all_equal": True,
        "tie_crossing_rank20": True,
    }
    assert score_statistics(list(range(40)))["tie_crossing_rank20"] is False
    scores = list(range(40))
    scores[20] = scores[19]
    assert score_statistics(scores)["tie_crossing_rank20"] is True
    with pytest.raises(ValueError):
        score_statistics([0] * 39 + [float("nan")])


def test_resumed_scores_recompute_ranking_and_reject_tampering():
    items = [{"id": f"p{i}", "nf4_score": float(i)} for i in range(40)]
    query = {"query_id": 42, "candidates": items}
    bf16 = [float(i + 1) for i in range(40)]
    nf4 = [i["nf4_score"] for i in items]
    row = {
        "query_id": 42,
        "candidate_ids": [i["id"] for i in items],
        "nf4_scores": nf4,
        "bf16_scores": bf16,
        "ranking_nf4_20": precision.sorted_by_qwen(items, nf4),
        "ranking_bf16_20": precision.sorted_by_qwen(items, bf16),
        "nf4_ties": score_statistics(nf4),
        "bf16_ties": score_statistics(bf16),
    }
    precision.validate_saved(query, row)
    for field in ("candidate_ids", "nf4_scores", "bf16_scores", "ranking_bf16_20", "bf16_ties"):
        bad = deepcopy(row)
        if field == "bf16_ties":
            bad[field]["all_equal"] = True
        elif field == "bf16_scores":
            bad[field][0] = float("nan")
        else:
            bad[field][0] = bad[field][-1]
        with pytest.raises(ValueError):
            precision.validate_saved(query, bad)


def test_document_and_warmup_keep_original_image_first_order(tmp_path):
    source, window = tmp_path / "source", tmp_path / "window"
    source.mkdir()
    window.mkdir()
    (source / "page-images").mkdir()
    stream = BytesIO()
    Image.new("RGB", (2, 2), color="white").save(stream, format="PNG")
    payload = stream.getvalue()
    (source / "page-images" / "7.img").write_bytes(payload)
    (source / "pages.json").write_text(json.dumps([{"corpus_id": 7}]), encoding="utf-8")
    (window / "image-sha256.json").write_text(
        json.dumps({"7": hashlib.sha256(payload).hexdigest()}), encoding="utf-8"
    )
    args = Namespace(source=source, window=window)
    item = {
        "corpus_id": 7,
        "image_sha256": hashlib.sha256(payload).hexdigest(),
        "text": "paper\ntext",
        "text_sha256": hashlib.sha256(b"paper\ntext").hexdigest(),
    }
    doc = precision.open_document(args, item)
    assert list(doc) == ["image", "text"]
    assert doc["image"].mode == "RGB" and doc["text"] == "paper\ntext"
    warm = precision.warm_up_document(args)
    assert list(warm) == ["image", "text"] and warm["text"] == "warm up"
    item["text"] = "tampered"
    with pytest.raises(ValueError, match="text hash"):
        precision.open_document(args, item)


def test_prepare_freezes_inputs_and_rejects_plan_tampering(tmp_path, monkeypatch):
    source, window, model, output = (tmp_path / n for n in ("source", "window", "model", "output"))
    for path in (source, window, model):
        path.mkdir()
    for name in precision.SOURCE_FILES:
        (source / name).write_text(name, encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"fixture-weights")
    for name in precision.MODEL_CONFIGS:
        path = model / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    image_hashes = {str(i): "fixture-image-hash" for i in range(40)}
    precision.write(window / "image-sha256.json", image_hashes)
    old_protocol = {
        "source_sha256": {n: precision.digest(source / n) for n in precision.SOURCE_FILES},
        "model_weight_sha256": precision.digest(model / "model.safetensors"),
        "image_manifest_sha256": precision.digest(window / "image-sha256.json"),
    }
    precision.write(window / "protocol.json", old_protocol)
    pages = [{"id": f"d:p{i}", "corpus_id": i, "text": "page"} for i in range(40)]
    candidates = [{"id": p["id"], "kind": "page", "title": "paper", "quote": "evidence"} for p in pages]
    text_hash = hashlib.sha256(b"paper\nevidence").hexdigest()
    scores = [
        {"id": p["id"], "rrf_rank": i + 1, "input_text_sha256": text_hash, "score": -0.5}
        for i, p in enumerate(pages)
    ]
    queries = {qid: {"query": f"question {qid}", "gold": {"secret": 2}} for qid in range(48)}
    for shard in range(2):
        rows = [{"query_id": qid, "scores": scores} for qid in queries if qid % 2 == shard]
        (window / f"scores-{shard}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    monkeypatch.setattr(
        precision,
        "load_inputs",
        lambda _: (
            pages,
            queries,
            {qid: {} for qid in queries},
            {qid: {} for qid in queries},
            {qid: {} for qid in queries},
        ),
    )
    monkeypatch.setattr(precision, "build_candidates", lambda *args: candidates)
    args = Namespace(source=source, window=window, output=output, qwen=model)
    precision.prepare(args)
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert len(plan) == 48 and all(len(row["candidates"]) == 40 for row in plan)
    assert "gold" not in (output / "plan.json").read_text(encoding="utf-8")
    precision.check(args)
    (output / "plan.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="plan changed"):
        precision.check(args)
