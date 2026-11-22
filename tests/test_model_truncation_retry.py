import asyncio
import json

import httpx
import pytest

from research_agent.config import Settings
from research_agent.llm import BudgetExceeded, ModelClient, ModelError
from research_agent.schemas import PlanOutput


def response(finish, content, tokens=10):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"total_tokens": tokens},
        },
    )


def client(tmp_path, handler):
    settings = Settings(
        data_dir=tmp_path,
        model_base_url="https://fixture.invalid/v1",
        model_name="fixture",
        model_api_key="fixture",
    )
    return ModelClient(settings, httpx.MockTransport(handler))


def test_length_retry_discards_partial_and_accounts_for_both_calls(tmp_path):
    requests, reservations, usage = [], [], []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return response("length", '{"questions":["incomplete', tokens=20)
        return response("stop", '{"questions":["complete"],"queries":[]}', tokens=30)

    result = asyncio.run(
        client(tmp_path, handler).structured(
            "task", {"source": "unchanged"}, PlanOutput, lambda: reservations.append(1), usage.append
        )
    )
    assert result.questions == ["complete"]
    assert len(requests) == len(reservations) == 2
    assert usage == [20, 30]
    assert requests[1]["messages"][:2] == requests[0]["messages"]
    assert "截断" in requests[1]["messages"][-1]["content"]
    assert "incomplete" not in json.dumps(requests[1], ensure_ascii=False)


def test_two_truncated_attempts_fail_without_partial_result(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return response("length", '{"questions":["partial')

    with pytest.raises(ModelError, match="未得到完整结果"):
        asyncio.run(client(tmp_path, handler).structured("task", {}, PlanOutput))
    assert len(calls) == 2


def test_truncation_retry_respects_budget_before_second_request(tmp_path):
    calls, reserved, usage = [], [], []

    def handler(request):
        calls.append(request)
        return response("length", "partial", tokens=19)

    def reserve():
        if reserved:
            raise BudgetExceeded("预算不足")
        reserved.append(1)

    with pytest.raises(BudgetExceeded):
        asyncio.run(client(tmp_path, handler).structured("task", {}, PlanOutput, reserve, usage.append))
    assert len(calls) == 1
    assert usage == [19]


@pytest.mark.parametrize("mode", ["default", "enabled", "disabled"])
def test_deepseek_thinking_is_explicit_and_never_sent_by_default(tmp_path, mode):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return response("stop", '{"questions":["complete"],"queries":[]}')

    settings = Settings(
        data_dir=tmp_path,
        model_base_url="https://api.deepseek.com/v1",
        model_name="fixture",
        model_api_key="fixture",
        model_deepseek_thinking=mode,
    )
    asyncio.run(ModelClient(settings, httpx.MockTransport(handler)).structured("task", {}, PlanOutput))
    if mode == "default":
        assert "thinking" not in requests[0]
    else:
        assert requests[0]["thinking"] == {"type": mode}


@pytest.mark.parametrize(
    "endpoint",
    ["https://other.example/v1", "http://api.deepseek.com/v1", "https://api.deepseek.com.evil.example/v1"],
)
def test_explicit_deepseek_setting_refuses_nonofficial_endpoint(tmp_path, endpoint):
    calls = []
    settings = Settings(
        data_dir=tmp_path,
        model_base_url=endpoint,
        model_name="fixture",
        model_api_key="fixture",
        model_deepseek_thinking="disabled",
    )
    with pytest.raises(ModelError, match="官方 HTTPS"):
        asyncio.run(
            ModelClient(settings, httpx.MockTransport(lambda req: calls.append(req))).structured(
                "task", {}, PlanOutput
            )
        )
    assert not calls
