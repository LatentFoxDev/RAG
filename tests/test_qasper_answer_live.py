import httpx
import pytest

from research_agent.config import Settings
from research_agent.learning.qasper_answer_live import (
    answer_references,
    request_once,
    validate_answer,
    validate_judgment,
)


def test_citations_require_original_exact_quote_and_selected_chunk():
    chunks = [{"id": "p:1", "text": "The result is 42 percent."}]
    value = dict(
        answer="42 percent",
        insufficient_evidence=False,
        citations=[dict(chunk_id="p:1", quote="42 percent"), dict(chunk_id="invented", quote="42 percent")],
    )
    result = validate_answer(value, chunks)
    assert result["citations"][0]["exact_match"] is True
    assert result["citations"][1]["exact_match"] is False
    assert result["all_citations_valid"] is False
    assert validate_answer({**value, "citations": []}, chunks)["all_citations_valid"] is False
    with pytest.raises(ValueError):
        validate_answer({**value, "insufficient_evidence": "false"}, chunks)


def test_annotations_are_alternative_answers_and_boolean_false_is_no():
    qa = {
        "answers": [
            {"answer": {"unanswerable": False, "yes_no": False}},
            {"answer": {"unanswerable": False, "extractive_spans": ["one", "two"]}},
            {"answer": {"unanswerable": True}},
        ]
    }
    assert answer_references(qa) == ["No", "one, two", "Unanswerable"]
    with pytest.raises(ValueError):
        validate_judgment({"answer_correctness": "yes", "citation_support": "supported", "reason": "x"})


def test_provider_usage_is_preserved_even_for_invalid_json(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        model_base_url="https://api.deepseek.com/v1",
        model_name="test",
        model_api_key="dummy",
    )

    def handler(request):
        return httpx.Response(
            200,
            json={
                "model": "test",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "choices": [{"finish_reason": "stop", "message": {"content": "invalid"}}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = request_once(client, settings, [{"role": "user", "content": "test"}], 256)
    assert result["status"] == "invalid_output_json"
    assert result["usage"]["total_tokens"] == 12


def test_failed_provider_response_never_echoes_body_or_secret(tmp_path):
    settings = Settings(
        data_dir=tmp_path,
        model_base_url="https://api.deepseek.com/v1",
        model_name="test",
        model_api_key="dummy",
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(402, text="dummy secret"))
    ) as client:
        result = request_once(client, settings, [{"role": "user", "content": "test"}], 256)
    assert result["http_status"] == 402
    assert "dummy" not in str(result)
