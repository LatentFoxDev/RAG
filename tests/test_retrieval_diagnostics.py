from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings


def project(client, title):
    return client.post("/api/projects", json={"title": title, "question": "科学检索"}).json()["id"]


def document(client, pid, title, text, year=None):
    response = client.post(
        f"/api/projects/{pid}/documents", json={"title": title, "content": text, "year": year}
    )
    assert response.status_code == 201
    return response.json()["id"]


def test_diagnostic_filters_sources_and_never_crosses_projects(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    with TestClient(create_app(settings)) as client:
        pid = project(client, "one")
        second = project(client, "two")
        old = document(client, pid, "old", "检索方法 evidence alpha", 2020)
        new = document(client, pid, "new", "检索方法 evidence beta", 2024)
        document(client, pid, "unknown", "检索方法 evidence unknown")
        foreign = document(client, second, "foreign", "检索方法 evidence foreign", 2024)
        route = f"/api/projects/{pid}/retrieve/diagnose"
        result = client.post(route, json={"query": "检索方法", "mode": "bm25", "year_from": 2024}).json()
        assert {item["document_id"] for item in result["results"]} == {new}
        assert result["trace"]["document_count"] == 1
        assert result["results"][0]["bm25_rank"] == 1
        assert result["results"][0]["semantic_score"] is None
        assert any("年份未知" in warning for warning in result["trace"]["warnings"])
        assert client.post(route, json={"query": "检索", "document_ids": [foreign]}).status_code == 404
        assert client.post(route, json={"query": "检索", "document_ids": []}).status_code == 422
        assert (
            client.post(route, json={"query": "检索", "year_from": 2025, "year_to": 2024}).status_code == 422
        )
        assert client.post(route, json={"query": "检索", "mode": "rrf"}).status_code == 503
        assert (
            client.post(route, json={"query": "检索", "document_ids": [old]}).json()["trace"][
                "document_count"
            ]
            == 1
        )


def test_diagnostic_vector_and_rrf_use_real_scoring_path_with_offline_vectors(tmp_path, monkeypatch):
    async def vectors(texts, client, cache_dir):
        return [[1.0, 0.0]] + [[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts[1:]]

    monkeypatch.setattr("research_agent.semantic.cached_embeddings", vectors)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        embedding_base_url="http://localhost:1234/v1",
        embedding_model="test",
    )
    with TestClient(create_app(settings)) as client:
        pid = project(client, "one")
        target = document(client, pid, "paper", "method alpha", 2024)
        route = f"/api/projects/{pid}/retrieve/diagnose"
        vector = client.post(route, json={"query": "question", "mode": "vector"})
        assert vector.status_code == 200
        assert vector.json()["results"][0]["document_id"] == target
        assert vector.json()["results"][0]["semantic_rank"] == 1
        fused = client.post(route, json={"query": "method", "mode": "rrf"})
        assert fused.status_code == 200
        assert fused.json()["results"][0]["bm25_rank"] == 1
        assert fused.json()["results"][0]["semantic_rank"] == 1


def test_local_embedding_warns_about_truncation_only_when_semantic_used(tmp_path, monkeypatch):
    from research_agent.local_embeddings import MODEL_ID

    async def vectors(texts, client, cache_dir):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("research_agent.semantic.cached_embeddings", vectors)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        embedding_base_url="http://localhost:1234/v1",
        embedding_model=MODEL_ID,
    )
    with TestClient(create_app(settings)) as client:
        pid = project(client, "论文")
        document(client, pid, "paper", "method alpha", 2024)
        route = f"/api/projects/{pid}/retrieve/diagnose"
        for mode in ("vector", "rrf"):
            result = client.post(route, json={"query": "method", "mode": mode})
            assert result.status_code == 200
            assert any("128" in warning for warning in result.json()["trace"]["warnings"])
        result = client.post(route, json={"query": "method", "mode": "bm25"})
        assert not any("128" in warning for warning in result.json()["trace"]["warnings"])


def test_windowed_embedding_diagnostic_reports_pooling_limit(tmp_path, monkeypatch):
    from research_agent.long_text_embeddings import LONG_MODEL_ID

    async def vectors(texts, client, cache_dir):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr("research_agent.semantic.cached_embeddings", vectors)
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        embedding_base_url="http://localhost:1234/v1",
        embedding_model=LONG_MODEL_ID,
    )
    with TestClient(create_app(settings)) as client:
        pid = project(client, "论文")
        document(client, pid, "paper", "method alpha", 2024)
        result = client.post(
            f"/api/projects/{pid}/retrieve/diagnose", json={"query": "method", "mode": "rrf"}
        )
    assert result.status_code == 200
    assert any("稀释局部信息" in warning for warning in result.json()["trace"]["warnings"])
