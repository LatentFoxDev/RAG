import asyncio
from collections import Counter

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.documents import add_document
from research_agent.semantic import AsyncEmbeddingClient, EmbeddingError, cached_embeddings


def settings(path, model="fixture"):
    return Settings(
        _env_file=None,
        data_dir=path,
        embedding_base_url="http://localhost:1234/v1",
        embedding_model=model,
    )


def test_import_persists_chunk_vectors_and_restart_only_embeds_the_query(tmp_path, monkeypatch):
    calls = []

    async def embed(self, texts):
        calls.extend(texts)
        return [[1.0, 0.0] if "target" in text or "\n" not in text else [0.0, 1.0] for text in texts]

    monkeypatch.setattr(AsyncEmbeddingClient, "embed", embed)
    app = create_app(settings(tmp_path))
    with TestClient(app) as client:
        project = app.state.store.create_project("论文", "证据")
        pid = project["id"]
        paper = client.post(
            f"/api/projects/{pid}/documents",
            json={"title": "Paper", "content": "The background is irrelevant. The target result is cited."},
        )
        assert paper.status_code == 201
        second = app.state.store.create_project("其他", "证据")["id"]
        other = client.post(
            f"/api/projects/{second}/documents",
            json={"title": "Other", "content": "The other target must stay out of this project."},
        )
        assert other.status_code == 201
        with app.state.store.connect() as conn:
            rows = conn.execute(
                "SELECT document_id, chunk_id, length(embedding) FROM text_chunk_vectors WHERE project_id=?",
                (pid,),
            ).fetchall()
        assert len(rows) == 1
        assert all(row[0] == paper.json()["id"] and row[2] == 8 for row in rows)
        assert calls == [
            "Paper\nThe background is irrelevant. The target result is cited.",
            "Other\nThe other target must stay out of this project.",
        ]

    assert not (tmp_path / "embedding_cache").exists()
    calls.clear()
    reopened = create_app(settings(tmp_path))
    with TestClient(reopened) as client:
        for query in ("question one", "question two"):
            response = client.post(
                f"/api/projects/{pid}/retrieve/diagnose", json={"query": query, "mode": "vector"}
            )
            assert response.status_code == 200, response.text
            (result,) = response.json()["results"]
            assert result["id"] == rows[0][1]
            assert result["text"] == "The background is irrelevant. The target result is cited."
            assert "matched_sentence" not in result
            assert result["semantic_score"] == 1
        assert calls == ["question one", "question two"]
        with reopened.state.store.connect() as conn:
            conn.execute("DELETE FROM records WHERE id=?", (paper.json()["id"],))
            assert conn.execute("SELECT DISTINCT project_id FROM text_chunk_vectors").fetchall() == [
                (second,)
            ]


def test_preexisting_documents_reuse_legacy_cache_and_retry_missing_vectors(tmp_path, monkeypatch):
    cfg = settings(tmp_path)
    app = create_app(cfg)
    store = app.state.store
    pid = store.create_project("旧资料", "证据")["id"]
    add_document(
        store,
        pid,
        {
            "title": "Paper",
            "content": "# Background\n\nLegacy cached passage.\n\n# Results\n\nPending missing passage.",
        },
    )
    chunks = store.list(pid, "chunk")
    assert len(chunks) == 2
    legacy_text, missing_text = [chunk["title"] + "\n" + chunk["text"] for chunk in chunks]
    with store.connect() as conn:
        conn.execute("DROP TABLE text_chunk_vectors")
        conn.execute("PRAGMA user_version=2")

    calls = Counter()

    async def embed(self, texts):
        calls.update(texts)
        if missing_text in texts and calls[missing_text] == 1:
            raise EmbeddingError("测试服务暂不可用")
        return [[0.0, 1.0] if text == missing_text else [1.0, 0.0] for text in texts]

    monkeypatch.setattr(AsyncEmbeddingClient, "embed", embed)
    asyncio.run(
        cached_embeddings([legacy_text], app.state.text_retrieval.embedding, tmp_path / "embedding_cache")
    )
    locations = list((tmp_path / "embedding_cache").iterdir())
    calls.clear()

    app = create_app(cfg)
    route = f"/api/projects/{pid}/retrieve/diagnose"
    with TestClient(app) as client:
        data = {"query": "question", "mode": "vector"}
        assert client.post(route, json=data).status_code == 503
        with app.state.store.connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM text_chunk_vectors").fetchone() == (0,)
        response = client.post(route, json=data)
        assert response.status_code == 200, response.text
        assert response.json()["results"][0]["text"] == "Legacy cached passage."
        assert client.post(route, json=data).status_code == 200
        assert calls == {"question": 3, missing_text: 2}

    assert list((tmp_path / "embedding_cache").iterdir()) == locations
    with app.state.store.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM text_chunk_vectors").fetchone() == (2,)
