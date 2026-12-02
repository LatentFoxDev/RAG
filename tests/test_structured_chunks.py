from io import BytesIO

from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.db import Store
from research_agent.documents import parse_document
from research_agent.structured_chunks import section_chunks
from research_agent.visual_answer import assert_sources_unchanged, prepare_sources


def test_pdf_sections_inherit_across_pages_and_keep_original_offsets():
    raw = BytesIO()
    canvas = Canvas(raw, invariant=1)
    canvas.bookmarkPage("procedure")
    canvas.addOutlineEntry("Device Protocol", "procedure")
    canvas.drawString(72, 750, "Device Protocol")
    canvas.drawString(72, 720, "We measured the response in two rooms.")
    canvas.drawString(72, 690, "2.1 Controls")
    canvas.drawString(72, 660, "The control sensors recorded ambient noise.")
    canvas.showPage()
    canvas.drawString(72, 750, "The same controls also recorded air temperature.")
    canvas.drawString(72, 735, "75 KV pairs 140 KV pairs 300 KV pairs")
    canvas.drawString(72, 720, "3 Results")
    canvas.drawString(72, 690, "The final comparison used the paired records.")
    canvas.save()
    parsed = parse_document("paper.pdf", raw.getvalue())
    assert parsed.metadata["paragraph_starts"]["第 1 页"]
    chunks = section_chunks(parsed.content, parsed.kind, parsed.metadata)
    assert [chunk["section_path"] for chunk in chunks] == [
        ["Device Protocol"],
        ["Device Protocol", "2.1 Controls"],
        ["Device Protocol", "2.1 Controls"],
        ["3 Results"],
    ]
    assert [chunk["locator"].split(" · ")[0] for chunk in chunks] == [
        "第 1 页",
        "第 1 页",
        "第 2 页",
        "第 2 页",
    ]
    for chunk in chunks:
        start, end = map(int, chunk["locator"].split("字符 ")[1].split("–"))
        assert parsed.content[start - 1 : end] == chunk["text"]


def test_all_text_channels_score_and_return_the_original_chunk(tmp_path, monkeypatch):
    text = "基线在数据集甲上评估。\n\n关闭模块后准确率下降三个百分点。"
    embedding_calls, rerank_calls = [], []

    async def embeddings(self, texts):
        embedding_calls.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    def rerank(query, candidates, *_):
        rerank_calls.append(query)
        (hit,) = candidates
        assert hit["text"] == text
        assert hit["bm25_rank"] == hit["semantic_rank"] == 1
        return [{**hit, "neural_score": 0.8, "neural_model": "fixture"}]

    monkeypatch.setattr("research_agent.semantic.AsyncEmbeddingClient.embed", embeddings)
    monkeypatch.setattr("research_agent.neural_ranker.rerank_remote", rerank)
    app = create_app(
        Settings(
            _env_file=None,
            data_dir=tmp_path,
            embedding_base_url="http://localhost:1234/v1",
            embedding_model="fixture",
            cross_encoder_url="http://127.0.0.1:18895",
            cross_encoder_token="fixture-token",
        )
    )
    with TestClient(app) as client:
        project = client.post("/api/projects", json={"title": "实验", "question": "准确率下降多少"}).json()[
            "id"
        ]
        response = client.post(
            f"/api/projects/{project}/documents",
            json={
                "title": "论文",
                "content": f"# 实验\n\n## 消融实验\n\n{text}",
            },
        )
        assert response.status_code == 201
        for mode, query in (("bm25", "下降三个百分点"), ("vector", "准确率变化")):
            diagnosis = client.post(
                f"/api/projects/{project}/retrieve/diagnose", json={"query": query, "mode": mode}
            )
            assert diagnosis.status_code == 200, diagnosis.text
            data = diagnosis.json()
            assert data["trace"]["corpus_chunks"] == 1
            assert data["trace"]["scored_unit"] == "chunk"
            (hit,) = data["results"]
            assert hit["section_path"] == ["实验", "消融实验"]
            assert "matched_sentence" not in hit
            assert hit["text"] == text
            assert app.state.store.get(project, "chunk", hit["id"])["text"] == text
        result = client.post(f"/api/projects/{project}/retrieve/unified", json={"query": "下降三个百分点"})
        assert result.status_code == 200, result.text
        sources, images = prepare_sources(
            app.state.store, project, result.json()["results"], include_images=False
        )
        assert not images
        assert sources[0]["text"] == text
        assert sources[0]["section_path"] == ["实验", "消融实验"]
        assert_sources_unchanged(app.state.store, project, sources)
        again = client.post(f"/api/projects/{project}/retrieve", json={"query": "下降三个百分点"})
        assert again.status_code == 200, again.text
        assert rerank_calls == ["下降三个百分点", "下降三个百分点"]
        assert embedding_calls == [f"论文\n{text}", "准确率变化", *rerank_calls]


def test_legacy_record_keeps_the_same_id_and_verbatim_text(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        store: Store = app.state.store
        project = store.create_project("旧课题", "原记录")
        doc_id = "old-document"
        store.put(
            project["id"], "document", {"title": "Old paper", "content": "fixture", "kind": "text"}, doc_id
        )
        text = "The first sentence gives background. We measured zirconium at 91.5 percent."
        record = store.put(
            project["id"],
            "chunk",
            {
                "document_id": doc_id,
                "title": "Old paper",
                "text": text,
                "locator": "正文 · 字符 1–73",
            },
        )
        response = client.post(f"/api/projects/{project['id']}/retrieve", json={"query": "zirconium"})
        assert response.status_code == 200, response.text
        (hit,) = response.json()["results"]
        assert hit["id"] == record["id"]
        assert "matched_sentence" not in hit
        assert hit["text"] == text
