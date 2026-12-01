import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient
from research_agent.multi_round_retrieval import (
    CoverageReview,
    RetrievalReflection,
    duplicate_query,
    merge_rounds,
    multi_round_search,
    source_memory,
    update_aspects,
    validate_proposal,
)


def result(id, text):
    return {
        "id": id,
        "kind": "chunk",
        "document_id": id,
        "title": id,
        "text": text,
        "quote": text,
        "locator": "正文",
        "chunk_locator": "正文",
        "chunk_id": id,
        "ranks": {"text": 1},
    }


def reflection(
    *, source="one", anchor="Lumen", query="Lumen evaluation", aspect_status="open", citation=None
):
    return RetrievalReflection.model_validate(
        {
            "aspects": [
                {
                    "aspect_id": "evaluation",
                    "description": "检查评估结果",
                    "status": aspect_status,
                    "evidence": [citation] if citation else [],
                }
            ],
            "next_query": {
                "aspect_id": "evaluation",
                "query": query,
                "anchor_source_id": source,
                "anchor_quote": anchor,
            },
            "reason": "核对评估结果",
        }
    )


def test_rejects_fabricated_or_unlocatable_support_and_keeps_missing_requirements():
    sources = [{"source_id": "one", "text": "RiverModel uses Lumen."}]
    previous = [{"aspect_id": "old", "description": "原有缺口", "status": "open", "evidence": []}]
    model = reflection(aspect_status="covered", citation={"source_id": "one", "quote": "not in source"})
    aspects = update_aspects(previous, model, sources)
    assert {item["aspect_id"] for item in aspects} == {"old", "evaluation"}
    assert next(item for item in aspects if item["aspect_id"] == "evaluation")["status"] == "open"
    assert validate_proposal(model.next_query, aspects, "RiverModel", sources, ["RiverModel"]) is None
    fake = reflection(anchor="Invented")
    assert (
        validate_proposal(fake.next_query, aspects, "RiverModel", sources, ["RiverModel"]) == "invalid_anchor"
    )
    absent = reflection(anchor="Lumen", query="different words")
    assert (
        validate_proposal(absent.next_query, aspects, "RiverModel", sources, ["RiverModel"])
        == "anchor_missing_in_query"
    )


def test_query_dedup_and_repeated_rounds_do_not_add_unlimited_votes():
    assert duplicate_query("RIVER model!", ["river model"])
    assert not duplicate_query("Lumen evaluation", ["RiverModel"])
    first = {"query": "a", "results": [result("a", "a"), result("b", "b")]}
    follow = {"query": "b", "results": [result("b", "b"), result("c", "c")]}
    once = merge_rounds([first, follow], 10)
    repeated = merge_rounds([first, follow, deepcopy(follow)], 10)
    assert [(r["id"], r["score"]) for r in once] == [(r["id"], r["score"]) for r in repeated]
    assert repeated[0]["id"] == "b" and len(repeated[0]["round_hits"]) == 3


def test_followup_adds_distinct_excerpts_to_the_same_page_without_extra_votes():
    def page(chunk_ids):
        return {
            **result("paper:p1", chunk_ids[0]),
            "kind": "page",
            "text_evidence": [
                {"chunk_id": chunk_id, "quote": chunk_id, "locator": "第 1 页"} for chunk_id in chunk_ids
            ],
        }

    first = {"results": [page(["caption", "method"])]}
    follow = {"results": [page(["method", "finding", "extra"])]}
    (merged,) = merge_rounds([first, follow], 8)
    assert [excerpt["chunk_id"] for excerpt in merged["text_evidence"]] == ["caption", "method", "finding"]
    assert merged["quote"] == "caption"
    assert merged["score"] == pytest.approx(2 / 61)
    assert len(first["results"][0]["text_evidence"]) == 2


def test_followup_text_reranker_failure_retains_first_round_and_reports_incomplete():
    from research_agent.neural_ranker import NeuralRankerError

    class Model:
        async def structured(self, task, data, schema, before_call, on_usage, **kwargs):
            before_call()
            on_usage(1)
            return reflection()

    async def retrieve(_query):
        raise NeuralRankerError("fixture unavailable")

    outcome = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert outcome["trace"]["stop_reason"] == "followup_failed"
    assert outcome["trace"]["status"] == "incomplete"
    assert [item["id"] for item in outcome["results"]] == ["one"]


def test_followup_quote_keeps_its_text_reranking_provenance():
    page = {**result("p", "page"), "quote": None, "chunk_id": None, "chunk_locator": None}
    later = {**result("p", "evidence"), "text_rerank_score": 0.8, "text_rerank_model": "fixture-bge"}
    merged = merge_rounds([{"results": [page]}, {"results": [later]}], 8)
    assert merged[0]["quote"] == "evidence"
    assert merged[0]["text_rerank_score"] == 0.8
    assert merged[0]["text_rerank_model"] == "fixture-bge"


def test_previously_cited_source_is_pinned_when_round_context_is_crowded():
    first = [result(f"old-{i}", f"old evidence {i}") for i in range(8)]
    later = [result(f"new-{i}", f"new evidence {i}") for i in range(15)]
    rounds = [{"results": first}, {"results": later}, {"results": later}]
    unpinned = source_memory(rounds)
    assert "old-7" not in {source["source_id"] for source in unpinned}
    pinned = source_memory(rounds, [{"source_id": "old-7", "quote": "old evidence 7"}])
    assert pinned[0]["source_id"] == "old-7" and pinned[0]["text"] == "old evidence 7"
    assert len(pinned) == 10


def test_independent_review_reopens_false_coverage_before_followup():
    class Model:
        def __init__(self):
            self.plans = 0
            self.reviews = 0

        async def structured(
            self, task, data, schema, before_call, on_usage, max_output_tokens, prefer_low_reasoning
        ):
            before_call()
            on_usage(10)
            if schema.__name__ == "CoverageReview":
                self.reviews += 1
                status = "insufficient" if self.reviews == 1 else "supported"
                return schema.model_validate(
                    {
                        "verdicts": [{"aspect_id": "evaluation", "status": status, "reason": "核对关系"}],
                        "requirements_complete": "yes",
                    }
                )
            self.plans += 1
            if self.plans == 1:
                return reflection(
                    aspect_status="covered",
                    citation={"source_id": "one", "quote": "RiverModel uses Lumen."},
                )
            if self.plans == 2:
                assert data["previous_aspects"][0]["status"] == "open"
                assert data["previous_aspects"][0]["review_feedback"] == "核对关系"
                return reflection()
            return reflection(
                aspect_status="covered",
                citation={"source_id": "two", "quote": "Lumen uses GraniteBench."},
            )

    async def retrieve(query):
        return [result("two", "Lumen uses GraniteBench."), result("one", "RiverModel uses Lumen.")]

    outcome = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert outcome["trace"]["stop_reason"] == "model_judged_covered"
    assert outcome["trace"]["coverage_reviews"][0]["rejected_aspects"] == ["evaluation"]
    assert len(outcome["trace"]["rounds"]) == 2
    assert outcome["trace"]["model_attempts"] == 5


def test_rejected_duplicate_query_falls_back_to_valid_anchored_alternative():
    class Model:
        def __init__(self):
            self.calls = 0

        async def structured(self, task, data, schema, before_call, on_usage, **kwargs):
            before_call()
            on_usage(1)
            self.calls += 1
            if self.calls == 1:
                value = reflection(source="question", anchor="RiverModel", query="RiverModel").model_dump()
                value["alternative_queries"] = [
                    {
                        "aspect_id": "evaluation",
                        "query": "Lumen evaluation",
                        "anchor_source_id": "one",
                        "anchor_quote": "Lumen",
                    }
                ]
                return schema.model_validate(value)
            return schema.model_validate(
                {"aspects": [{"aspect_id": "evaluation", "description": "检查评估结果", "status": "open"}]}
            )

    calls = []

    async def retrieve(query):
        calls.append(query)
        return [result("two", "Lumen uses GraniteBench.")]

    outcome = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert calls == ["Lumen evaluation"]
    assert outcome["trace"]["rejected_queries"][0]["reason"] == "duplicate_query"
    assert outcome["trace"]["rounds"][1]["query"] == "Lumen evaluation"


def test_review_identifies_missing_question_requirement_and_continues_search():
    class Model:
        def __init__(self):
            self.plans = 0
            self.reviews = 0

        async def structured(self, task, data, schema, before_call, on_usage, **kwargs):
            before_call()
            on_usage(1)
            if schema is CoverageReview:
                self.reviews += 1
                verdicts = [
                    {"aspect_id": item["aspect_id"], "status": "supported", "reason": "可定位"}
                    for item in data["aspects"]
                ]
                return schema.model_validate(
                    {
                        "verdicts": verdicts,
                        "requirements_complete": "no" if self.reviews == 1 else "yes",
                        "missing_requirements": [{"aspect_id": "benchmark", "description": "核对评估基准"}]
                        if self.reviews == 1
                        else [],
                    }
                )
            self.plans += 1
            method = {
                "aspect_id": "method",
                "description": "核对使用的方法",
                "status": "covered",
                "evidence": [{"source_id": "one", "quote": "RiverModel uses Lumen."}],
            }
            if self.plans == 1:
                return schema.model_validate({"aspects": [method]})
            benchmark = {"aspect_id": "benchmark", "description": "核对评估基准", "status": "open"}
            if self.plans == 2:
                assert any(
                    item["aspect_id"] == "benchmark" and item["status"] == "open"
                    for item in data["previous_aspects"]
                )
                return schema.model_validate(
                    {
                        "aspects": [method, benchmark],
                        "next_query": {
                            "aspect_id": "benchmark",
                            "query": "Lumen evaluation",
                            "anchor_source_id": "one",
                            "anchor_quote": "Lumen",
                        },
                    }
                )
            benchmark.update(
                status="covered", evidence=[{"source_id": "two", "quote": "Lumen uses GraniteBench."}]
            )
            return schema.model_validate({"aspects": [method, benchmark]})

    async def retrieve(query):
        return [result("two", "Lumen uses GraniteBench."), result("one", "RiverModel uses Lumen.")]

    outcome = asyncio.run(
        multi_round_search(
            "RiverModel method and benchmark",
            [result("one", "RiverModel uses Lumen.")],
            retrieve,
            Model(),
            limit=8,
        )
    )
    assert outcome["trace"]["stop_reason"] == "model_judged_covered"
    assert outcome["trace"]["coverage_reviews"][0]["added_requirements"] == ["benchmark"]
    assert len(outcome["trace"]["rounds"]) == 2


def test_uncertain_requirement_coverage_cannot_finish_as_complete():
    class Model:
        async def structured(self, task, data, schema, before_call, on_usage, **kwargs):
            before_call()
            if schema is CoverageReview:
                return schema.model_validate(
                    {"verdicts": [{"aspect_id": "evaluation", "status": "supported", "reason": "可定位"}]}
                )
            return reflection(
                aspect_status="covered", citation={"source_id": "one", "quote": "RiverModel uses Lumen."}
            )

    async def retrieve(query):
        raise AssertionError("没有明确缺口时不能虚构补检")

    value = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert value["trace"]["stop_reason"] == "review_incomplete"
    assert value["trace"]["status"] == "incomplete"


def test_review_failure_and_model_timeout_never_report_completed(monkeypatch):
    import research_agent.multi_round_retrieval as module

    class Model:
        async def structured(self, task, data, schema, before_call, on_usage, **kwargs):
            before_call()
            if schema is CoverageReview:
                await asyncio.sleep(0.1)
            return reflection(
                aspect_status="covered", citation={"source_id": "one", "quote": "RiverModel uses Lumen."}
            )

    async def retrieve(query):
        raise AssertionError("复核超时后不能继续补检")

    monkeypatch.setattr(module, "MODEL_TIMEOUT_SECONDS", 0.01)
    value = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert value["trace"]["stop_reason"] == "review_error"
    assert value["trace"]["error_code"] == "timeout"
    assert value["trace"]["status"] == "incomplete" and value["trace"]["model_tokens"] is None
    assert value["results"][0]["id"] == "one"


@pytest.mark.parametrize("thinking", ["default", "enabled", "disabled"])
def test_short_controller_effort_is_deepseek_specific_and_respects_disabled(tmp_path, thinking):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_base_url="https://api.deepseek.com/v1",
        model_name="fixture",
        model_api_key=SecretStr("test-only"),
        model_deepseek_thinking=thinking,
    )
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        value = {"verdicts": []}
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]},
        )

    client = ModelClient(settings, transport=httpx.MockTransport(handle))
    asyncio.run(
        client.structured("check", {}, CoverageReview, max_output_tokens=2500, prefer_low_reasoning=True)
    )
    assert bodies[0]["max_tokens"] == 2500
    assert bodies[0].get("reasoning_effort") == (None if thinking == "disabled" else "low")
    assert bodies[0].get("thinking") == ({"type": thinking} if thinking != "default" else None)


@pytest.mark.parametrize(
    "problem", ["invalid_anchor", "duplicate_query", "no_new_top_candidates", "model_error"]
)
def test_stop_conditions_preserve_completed_results(problem):
    class Model:
        async def structured(
            self, task, data, schema, before_call, on_usage, max_output_tokens, prefer_low_reasoning
        ):
            before_call()
            on_usage(15)
            if problem == "model_error":
                from research_agent.llm import ModelError

                raise ModelError("upstream unavailable")
            if problem == "invalid_anchor":
                return reflection(anchor="Invented")
            if problem == "duplicate_query":
                return reflection(source="question", anchor="RiverModel", query="RiverModel")
            return reflection()

    calls = []

    async def retrieve(query):
        calls.append(query)
        return [result("one", "RiverModel uses Lumen.")]

    outcome = asyncio.run(
        multi_round_search(
            "RiverModel", [result("one", "RiverModel uses Lumen.")], retrieve, Model(), limit=8
        )
    )
    assert outcome["trace"]["stop_reason"] == problem
    assert outcome["results"][0]["id"] == "one"
    assert outcome["trace"]["status"] == "incomplete"
    assert len(calls) == (1 if problem == "no_new_top_candidates" else 0)


def test_actual_api_and_provider_protocol_executes_grounded_multihop_and_keeps_scope(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_name="fixture",
        model_base_url="https://provider.invalid/v1",
        model_api_key=SecretStr("test-only"),
        model_max_tokens=6000,
        embedding_base_url="",
        embedding_model="",
    )
    calls = []

    def handle(request):
        body = json.loads(request.content)
        assert body["max_tokens"] == 4096
        assert "reasoning_effort" not in body  # Other providers receive no DeepSeek-only parameters.
        schema = json.loads(body["messages"][0]["content"].rsplit("\n", 1)[1])
        payload = json.loads(body["messages"][1]["content"])["data"]
        if schema["title"] == "CoverageReview":
            calls.append(payload)
            value = {
                "verdicts": [{"aspect_id": "evaluation", "status": "supported", "reason": "支持"}],
                "requirements_complete": "yes",
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
                    "usage": {"total_tokens": 42},
                },
            )
        assert all("outsider" not in source["text"] for source in payload["sources"])
        assert "image_base64" not in json.dumps(payload)
        calls.append(payload)
        one = next(source for source in payload["sources"] if "RiverModel" in source["text"])
        aspect = {
            "aspect_id": "evaluation",
            "description": "查找 RiverModel 的评估基准",
            "status": "open",
            "evidence": [],
        }
        if len(calls) == 1:
            proposed = {
                "aspect_id": "evaluation",
                "query": "Lumen evaluation benchmark",
                "anchor_source_id": one["source_id"],
                "anchor_quote": "Lumen",
            }
        else:
            two = next(source for source in payload["sources"] if "GraniteBench" in source["text"])
            aspect.update(
                status="covered",
                evidence=[{"source_id": two["source_id"], "quote": "Lumen is evaluated on GraniteBench."}],
            )
            proposed = None
        value = {"aspects": [aspect], "next_query": proposed, "reason": "test"}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}],
                "usage": {"total_tokens": 42},
            },
        )

    model = ModelClient(settings, transport=httpx.MockTransport(handle))
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"title": "p", "question": "q"}).json()["id"]
        other = client.post("/api/projects", json={"title": "other", "question": "q"}).json()["id"]
        for title, text in (
            ("source 1", "RiverModel uses Lumen."),
            ("source 2", "Lumen is evaluated on GraniteBench."),
        ):
            client.post(
                f"/api/projects/{pid}/documents", json={"title": title, "content": text}
            ).raise_for_status()
        client.post(
            f"/api/projects/{other}/documents", json={"title": "other", "content": "outsider Lumen"}
        ).raise_for_status()
        response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "RiverModel"})
        assert response.status_code == 200, response.text
        data = response.json()
        trace = data["trace"]["multi_round"]
        assert len(calls) == 3 and trace["model_attempts"] == 3 and trace["model_tokens"] == 126
        assert trace["stop_reason"] == "model_judged_covered"
        assert trace["rounds"][1]["query"] == "Lumen evaluation benchmark"
        assert trace["rounds"][1]["new_top20"] == 1
        assert {item["text"] for item in data["results"]} == {
            "RiverModel uses Lumen.",
            "Lumen is evaluated on GraniteBench.",
        }
