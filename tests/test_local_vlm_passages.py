import asyncio
import base64
import copy
import json

import httpx
import pytest

from research_agent.config import Settings
from research_agent.llm import ModelError
from research_agent.schemas import VisualAnswerOutput
from scripts.local_vlm_passages import (
    PASSAGE_ID,
    PassageAnswer,
    answer_labels,
    expand_answer,
    make_input,
    passage_prompt,
)
from scripts.local_vlm_study_client import StudyClient


@pytest.fixture
def packet_fixture():
    return {
        "question": "测试样例用了多少个分组？",
        "sources": [
            {
                "source_id": "T1",
                "kind": "chunk",
                "document_id": "fixture",
                "title": "测试存档",
                "text": "The team ran three groups.  这是第二句独立的原文。",
            },
            {
                "source_id": "P2",
                "kind": "page_image",
                "document_id": "fixture",
                "title": "测试存档",
                "page_number": 7,
                "pdf_sha256": "a" * 64,
                "image_sha256": "b" * 64,
                "text": "测试用图注。",
            },
        ],
    }


def test_offline_labels_expand_to_the_original_interval(packet_fixture):
    source = packet_fixture["sources"][0]["text"]
    expected = {
        "status": "answerable",
        "claims": [{"text": "三个", "references": [{"source_id": "T1", "quote": "ran three groups."}]}],
    }
    data, bindings = make_input(packet_fixture, ["P2"])
    labels = answer_labels(expected, packet_fixture["sources"], bindings)
    assert labels["claims"][0]["evidence_ids"] == ["T1.S1"]
    assert "target" not in data and "bindings" not in data
    binding = bindings["T1.S1"]
    answer = expand_answer(PassageAnswer.model_validate(labels), packet_fixture["sources"], bindings)
    assert (
        answer.claims[0].references[0].quote
        == source[binding["start"] : binding["end"]]
        == "The team ran three groups."
    )
    assert set(bindings) == {"T1.S1", "T1.S2", "P2.I"}
    assert data["sources"][1]["page"] == 7


@pytest.mark.parametrize("ids", [["P1.I"], ["T9.S1"], ["P2.I", "P2.I"]])
def test_offline_rejects_foreign_or_repeated_references(packet_fixture, ids):
    _, bindings = make_input(packet_fixture, ["P2"])
    value = PassageAnswer(status="answerable", claims=[{"text": "测试事实", "evidence_ids": ids}])
    with pytest.raises(ValueError):
        expand_answer(value, packet_fixture["sources"], bindings)


def test_no_gold_reference_is_inserted_in_the_input(packet_fixture):
    original = copy.deepcopy(packet_fixture)
    data, bindings = make_input(packet_fixture, ["P2"])
    invented = {
        "status": "answerable",
        "claims": [{"text": "测试", "references": [{"source_id": "T1", "quote": "a made up quote"}]}],
    }
    assert answer_labels(invented, packet_fixture["sources"], bindings) is None
    assert (data, bindings) == make_input(original, ["P2"])
    with pytest.raises(ValueError):
        make_input(packet_fixture, [])
    packet_fixture["sources"].append(packet_fixture["sources"][0])
    with pytest.raises(ValueError):
        make_input(packet_fixture, ["P2"])


@pytest.mark.parametrize("handle", ["T1.S1", "P2.I", "P2.S42"])
def test_frozen_offline_prompt_matches_serving_and_binds_the_original(packet_fixture, handle):
    expected_input, _ = make_input(packet_fixture, ["P2"])
    system, text, schema = passage_prompt(expected_input, review=False)
    image = b"\x89PNG\r\n\x1a\n" + b"fixture"

    def reply(request):
        assert request.url.host == "127.0.0.1" and "Authorization" not in request.headers
        body = json.loads(request.content)
        assert body["response_format"]["schema"] == schema.model_json_schema()
        assert body["messages"][0]["content"] == system
        parts = body["messages"][1]["content"]
        assert "P2.I" in parts[0]["text"]
        assert base64.b64decode(parts[1]["image_url"]["url"].split(",")[1]) == image
        assert parts[-1]["text"] == text
        content = {"status": "answerable", "claims": [{"text": "Three", "evidence_ids": [handle]}]}
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(content)}}], "usage": {"total_tokens": 42}},
        )

    url = "http://127.0.0.1:8894/v1"
    settings = Settings(
        _env_file=None,
        local_answer_base_url=url,
        local_answer_model_name="fixture",
        model_base_url=url,
        local_answer_image_position="first",
    )
    client = StudyClient(settings, PASSAGE_ID, transport=httpx.MockTransport(reply))
    usage = []
    call = client.structured(
        "测试", packet_fixture, VisualAnswerOutput, images=[("P2", image)], on_usage=usage.append
    )
    if handle == "P2.S42":
        with pytest.raises(ModelError):
            asyncio.run(call)
    else:
        value = asyncio.run(call)
        assert value.claims[0].references[0].source_id == handle.split(".")[0]
        assert value.claims[0].references[0].quote == (
            "" if handle == "P2.I" else "The team ran three groups."
        )
        assert usage == [42]
