import asyncio
from collections import Counter

import pytest
from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.documents import add_document
from research_agent.lexical_index import IndexedLexicalQuery, read_lexical
from research_agent.semantic import AsyncEmbeddingClient, EmbeddingError, cached_embeddings, retrieve_pool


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


def test_indexed_hybrid_loads_only_the_candidate_union_and_preserves_scores(tmp_path, monkeypatch):
    app = create_app(settings(tmp_path))
    store, engine = app.state.store, app.state.text_retrieval
    pid = store.create_project("课题", "排序")["id"]
    primary = store.put(pid, "document", {"title": "Primary"}, "primary")["id"]
    excluded = store.put(pid, "document", {"title": "Excluded"}, "excluded")["id"]
    values = [
        ("a", primary, "target phrase target phrase", [0.0, 1.0]),
        ("b", primary, "target phrase", [-1.0, 0.0]),
        ("c", primary, "target phrase too long to outrank another candidate", [0.0, 1.0]),
        ("d", primary, "independent evidence", [1.0, 0.0]),
        ("e", primary, "another semantic match", [1.0, 0.0]),
        ("f", primary, "later semantic tie", [1.0, 0.0]),
        ("g", excluded, "target phrase from outside the scope", [1.0, 0.0]),
    ]
    chunks = [
        store.put(
            pid,
            "chunk",
            {"document_id": doc, "title": "Paper", "text": text, "locator": "第 1 页"},
            chunk_id,
        )
        for chunk_id, doc, text, _ in values
    ]
    query = "target phrase"
    vectors = {f"Paper\n{text}": vector for _, _, text, vector in values}

    async def embed(self, texts):
        return [vectors.get(text, [1.0, 0.0]) for text in texts]

    monkeypatch.setattr(AsyncEmbeddingClient, "embed", embed)

    async def compare():
        await engine.text_vectors.ensure(pid, chunks, engine.embedding)
        expected = await retrieve_pool(
            query,
            [chunk for chunk in chunks if chunk["document_id"] == primary],
            engine.embedding,
            tmp_path,
            candidate_limit=2,
            rrf_k=37,
            vector_index=engine.text_vectors,
            project_id=pid,
        )
        fetched = []
        original = IndexedLexicalQuery.read_chunks

        def track_read(self, ids):
            ids = list(ids)
            fetched.append(set(ids))
            return original(self, ids)

        monkeypatch.setattr(IndexedLexicalQuery, "read_chunks", track_read)
        indexed = read_lexical(store, pid, query, {primary})
        actual = await retrieve_pool(
            query,
            indexed,
            engine.embedding,
            tmp_path,
            candidate_limit=2,
            rrf_k=37,
            vector_index=engine.text_vectors,
        )
        assert [row["id"] for row in expected] == ["a", "d", "b", "e"]
        assert fetched == [{"a", "b", "d", "e"}]
        assert actual == expected

        store.update(pid, "chunk", "a", {"locator": "第 2 页"})
        with pytest.raises(ValueError, match="检索片段已变化"):
            indexed.read_chunks(["a"])

    asyncio.run(compare())


def test_v3_lexical_metadata_migration_keeps_postings_and_existing_vectors(tmp_path, monkeypatch):
    cfg = settings(tmp_path)
    app = create_app(cfg)
    store, engine = app.state.store, app.state.text_retrieval
    pid = store.create_project("旧资料", "检索")["id"]
    doc = add_document(store, pid, {"title": "Paper", "content": "Searchable target passage."})
    chunks = store.document_chunks(pid, doc["id"])

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(AsyncEmbeddingClient, "embed", embed)
    asyncio.run(engine.text_vectors.ensure(pid, chunks, engine.embedding))
    with store.connect() as conn:
        conn.execute("ALTER TABLE chunk_lexical_stats DROP COLUMN document_id")
        conn.execute("ALTER TABLE chunk_lexical_stats DROP COLUMN text_sha256")
        conn.execute("PRAGMA user_version=3")

    def unexpected_tokenization(_chunk):
        raise AssertionError("迁移已有倒排索引无需重新分词")

    async def query_only(self, texts):
        assert texts == ["target"]
        return [[1.0, 0.0]]

    monkeypatch.setattr("research_agent.lexical_index.lexical_terms", unexpected_tokenization)
    monkeypatch.setattr(AsyncEmbeddingClient, "embed", query_only)
    reopened = create_app(cfg)
    with TestClient(reopened) as client:
        response = client.post(
            f"/api/projects/{pid}/retrieve/diagnose", json={"query": "target", "mode": "rrf"}
        )
        assert response.status_code == 200, response.text
        (row,) = response.json()["results"]
        assert row["id"] == chunks[0]["id"]
        assert row["bm25_rank"] == row["semantic_rank"] == 1
