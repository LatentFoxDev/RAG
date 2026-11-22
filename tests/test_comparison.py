"""Offline comparison contract tests; these do not measure real model quality."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from research_agent.api import create_app
from research_agent.comparison import MAX_CHARS_PER_DOCUMENT, MAX_CHUNKS_PER_DOCUMENT
from research_agent.config import Settings
from research_agent.llm import ModelError


class ComparisonModel:
    def __init__(self, transform=None):
        self.transform = transform
        self.payloads = []

    async def structured(self, task, payload, schema, before_call=None, on_usage=None):
        assert schema.__name__ == "ComparisonOutput"
        if before_call:
            before_call()
        if on_usage:
            on_usage(42)
        self.payloads.append(payload)
        cells = []
        for document in payload["documents"]:
            chunk = document["sources"][0] if document["sources"] else None
            for field in payload["fields"]:
                cells.append(
                    dict(
                        document_id=document["id"],
                        field=field["id"],
                        value="模型归纳的字段内容",
                        status="reported" if chunk else "insufficient",
                        conditions="指标定义和评测数据尚未确认一致，不能直接比较优劣。",
                        evidence=[dict(chunk_id=chunk["id"], quote=chunk["text"][:25])] if chunk else [],
                    )
                )
        first_field = payload["fields"][0]["id"]
        differences = [
            dict(
                field=first_field,
                summary="两篇资料描述了不同的方法。",
                conditions="适用条件仍需人工核查，不据此判定优劣。",
                evidence=[
                    cell["evidence"][0] for cell in cells if cell["field"] == first_field and cell["evidence"]
                ],
            )
        ]
        value = dict(cells=cells, differences=differences)
        if self.transform:
            value = self.transform(value, payload)
        # Deliberately return raw dictionaries: the application must validate even
        # injected clients; production ModelClient also validates its HTTP response.
        return value


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_name="test-comparison",
        model_api_key=SecretStr("test-key"),
        embedding_base_url="",
        embedding_model="",
        ranker_path="",
        cross_encoder_path="",
    )


def seed(client, count=2, long=False):
    pid = client.post("/api/projects", json={"title": "论文比较测试", "question": "比较方法和条件"}).json()[
        "id"
    ]
    documents = []
    for index in range(count):
        content = f"论文 {index} 的方法依赖特定数据集与评测协议，指标不能直接跨条件比较。"
        if long:
            content += "\n\n" + ("method results dataset discussion 研究资料的细节需要结合条件解释。\n" * 600)
        documents.append(
            client.post(
                f"/api/projects/{pid}/documents",
                json=dict(title=f"论文 {index}", content=content, kind="abstract" if index == 1 else "text"),
            ).json()["id"]
        )
    return pid, documents


def request(documents, **kwargs):
    return dict(
        document_ids=documents, question="这些论文方法有何差异？", fields=["method", "metrics"], **kwargs
    )


def test_comparison_persists_matrix_sources_usage_and_history(settings):
    model = ComparisonModel()
    app = create_app(settings, model)
    with TestClient(app) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 201, response.text
        result = response.json()
        assert len(result["cells"]) == 4
        assert result["usage"] == {"model_calls": 1, "tokens_used": 42}
        assert result["verification"] == "model_assisted"
        assert result["documents"][1]["source_scope"] == "仅摘要"
        assert result["differences"][0]["status"] == "model_assessed"
        for cell in result["cells"]:
            assert cell["status"] == "reported"
            for citation in cell["citations"]:
                assert citation["document_id"] == cell["document_id"]
                original = app.state.store.get(pid, "chunk", citation["chunk_id"])
                assert citation["quote"] in original["text"]
                assert citation["locator"] == original["locator"]
        assert client.get(f"/api/projects/{pid}/comparisons").json() == [result]
        assert client.get(f"/api/projects/{pid}/workspace").json()["comparisons"] == [result]
        assert client.get(f"/api/projects/{pid}/export").json()["comparisons"] == [result]
    with TestClient(create_app(settings, model)) as client:
        assert client.get(f"/api/projects/{pid}/comparisons/{result['id']}").json() == result


def test_comparison_is_project_scoped_before_model_call(settings):
    model = ComparisonModel()
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client)
        other, foreign = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request([documents[0], foreign[0]]))
        assert response.status_code == 404 and model.payloads == []
        result = client.post(f"/api/projects/{pid}/compare", json=request(documents)).json()
        assert client.get(f"/api/projects/{other}/comparisons/{result['id']}").status_code == 404
        assert client.get(f"/api/projects/{other}/comparisons").json() == []
        assert {d["id"] for d in model.payloads[0]["documents"]} == set(documents)


@pytest.mark.parametrize(
    "attack", ["foreign_paper", "invented_chunk", "invented_quote", "no_evidence", "empty_value"]
)
def test_invalid_field_citation_hides_value_and_dependent_difference(settings, attack):
    def transform(output, payload):
        cell = output["cells"][0]
        if attack == "foreign_paper":
            cell["evidence"] = deepcopy(output["cells"][2]["evidence"])
        elif attack == "invented_chunk":
            cell["evidence"][0]["chunk_id"] = "not-a-provided-chunk"
        elif attack == "invented_quote":
            cell["evidence"][0]["quote"] = "这是一条从未出现在原文中的虚构引文。"
        elif attack == "no_evidence":
            cell["evidence"] = []
        else:
            cell["value"] = ""
        return output

    with TestClient(create_app(settings, ComparisonModel(transform))) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 201
        result = response.json()
        cell = result["cells"][0]
        assert cell["status"] == "insufficient" and cell["value"] == "" and cell["citations"] == []
        assert result["differences"][0]["status"] == "insufficient"
        assert result["differences"][0]["citations"] == []


def test_not_found_and_omitted_fields_do_not_invent_missing_information(settings):
    def transform(output, payload):
        output["cells"][0].update(status="not_found", value="不得展示的猜测", evidence=[])
        output["cells"].pop()
        return output

    with TestClient(create_app(settings, ComparisonModel(transform))) as client:
        pid, documents = seed(client)
        result = client.post(f"/api/projects/{pid}/compare", json=request(documents)).json()
        assert len(result["cells"]) == 4
        assert result["cells"][0]["status"] == "not_found"
        assert result["cells"][0]["value"] == ""
        assert "片段" in result["cells"][0]["reason"]
        assert result["cells"][-1]["status"] == "insufficient"


@pytest.mark.parametrize(
    "attack", ["duplicate", "unknown_document", "unknown_field", "extra_property", "duplicate_difference"]
)
def test_ambiguous_or_malformed_model_structure_is_rejected_without_saving(settings, attack):
    def transform(output, payload):
        if attack == "duplicate":
            output["cells"].append(output["cells"][0].copy())
        elif attack == "unknown_document":
            output["cells"][0]["document_id"] = "other-document"
        elif attack == "unknown_field":
            output["cells"][0]["field"] = "limitations"
        elif attack == "extra_property":
            output["arbitrary_instructions"] = "do something"
        else:
            output["differences"].append(output["differences"][0].copy())
        return output

    with TestClient(create_app(settings, ComparisonModel(transform))) as client:
        pid, documents = seed(client)
        assert client.post(f"/api/projects/{pid}/compare", json=request(documents)).status_code == 503
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []


@pytest.mark.parametrize("change", ["duplicate", "one", "six", "duplicate_fields", "unknown_fields", "extra"])
def test_request_bounds_are_validated_before_model_call(settings, change):
    model = ComparisonModel()
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client)
        data = request(documents)
        if change == "duplicate":
            data["document_ids"] = [documents[0], documents[0]]
        elif change == "one":
            data["document_ids"] = documents[:1]
        elif change == "six":
            data["document_ids"] = [str(i) for i in range(6)]
        elif change == "duplicate_fields":
            data["fields"] = ["method", "method"]
        elif change == "unknown_fields":
            data["fields"] = ["winner"]
        else:
            data["run_shell"] = "not allowed"
        assert client.post(f"/api/projects/{pid}/compare", json=data).status_code == 422
        assert model.payloads == []


def test_no_model_configuration_never_generates_a_comparison(settings):
    settings.model_name = ""
    settings.model_api_key = SecretStr("")
    model = ComparisonModel()
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 503 and "尚未配置" in response.json()["detail"]
        assert model.payloads == []
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []


def test_long_papers_keep_separate_bounded_context_and_explicit_scope(settings):
    model = ComparisonModel()
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client, long=True)
        result = client.post(f"/api/projects/{pid}/compare", json=request(documents)).json()
        for doc in model.payloads[0]["documents"]:
            assert doc["sources"] and len(doc["sources"]) <= MAX_CHUNKS_PER_DOCUMENT
            assert sum(len(c["text"]) for c in doc["sources"]) <= MAX_CHARS_PER_DOCUMENT
            assert {c["document_id"] for c in doc["sources"]} == {doc["id"]}
        assert all(doc["truncated"] for doc in result["documents"])


def test_unregistered_generated_links_are_removed_from_cells_and_differences(settings):
    def transform(output, payload):
        output["cells"][0]["value"] = "模型归纳 https://invented.example/claim"
        output["differences"][0]["conditions"] = "来源 https://invented.example/conditions"
        return output

    with TestClient(create_app(settings, ComparisonModel(transform))) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 201 and "https://invented.example" not in response.text


@pytest.mark.parametrize("changed", ["document", "chunk"])
def test_source_changes_during_generation_reject_stale_comparison(settings, changed):
    app = create_app(settings, ComparisonModel())

    def transform(output, payload):
        doc = payload["documents"][0]
        if changed == "document":
            app.state.store.update(pid, "document", doc["id"], {"content": "已替换的新文档"})
        else:
            chunk = doc["sources"][0]
            app.state.store.update(pid, "chunk", chunk["id"], {"text": chunk["text"] + "追加内容"})
        return output

    app.state.engine.model.transform = transform
    with TestClient(app) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 422 and "变化" in response.json()["detail"]
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []


def test_model_failure_does_not_save_partial_comparison(settings):
    def fail(output, payload):
        raise ModelError("测试模型连接失败")

    with TestClient(create_app(settings, ComparisonModel(fail))) as client:
        pid, documents = seed(client)
        assert client.post(f"/api/projects/{pid}/compare", json=request(documents)).status_code == 503
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []


def test_comparison_budget_bounds_model_retries(settings):
    class RepeatingModel:
        async def structured(self, task, payload, schema, before_call=None, on_usage=None):
            for _ in range(3):
                before_call()
            raise AssertionError("third model call must be blocked")

    with TestClient(create_app(settings, RepeatingModel())) as client:
        pid, documents = seed(client)
        response = client.post(f"/api/projects/{pid}/compare", json=request(documents))
        assert response.status_code == 503 and "两次" in response.json()["detail"]
        assert client.get(f"/api/projects/{pid}/comparisons").json() == []


def test_complete_maximum_matrix_and_default_fields(settings):
    model = ComparisonModel()
    with TestClient(create_app(settings, model)) as client:
        pid, documents = seed(client, count=5)
        data = dict(document_ids=documents)
        response = client.post(f"/api/projects/{pid}/compare", json=data)
        assert response.status_code == 201 and len(response.json()["cells"]) == 25
        data["fields"] = ["research_question", *response.json()["fields"]]
        response = client.post(f"/api/projects/{pid}/compare", json=data)
        assert response.status_code == 201 and len(response.json()["cells"]) == 30
