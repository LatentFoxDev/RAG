import base64
import json
import re
import sys
import threading
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from research_agent.api import create_app
from research_agent.config import Settings
from research_agent.llm import ModelClient


def sample_pdf(*pages):
    output = BytesIO()
    canvas = Canvas(output, pagesize=(400, 400), invariant=1)
    canvas.setTitle("Visual research")
    for color, text in pages:
        canvas.setFillColorRGB(*color)
        canvas.rect(0, 0, 400, 400, fill=1, stroke=0)
        if text:
            canvas.setFillColorRGB(0, 0, 0)
            canvas.drawString(20, 380, text)
        canvas.showPage()
    canvas.save()
    return output.getvalue()


def image_bytes(color):
    output = BytesIO()
    Image.new("RGB", (50, 50), color).save(output, "PNG")
    return output.getvalue()


class FakeVisualEncoder:
    identity = "fixture-model-v1"
    dimension = 2

    def __init__(self):
        self.image_calls = 0
        self.fail_at = None

    def encode_images(self, images):
        result = []
        for image in images:
            self.image_calls += 1
            if self.fail_at == self.image_calls:
                raise RuntimeError("injected failure")
            with Image.open(BytesIO(image)) as decoded:
                pixel = decoded.convert("RGB").getpixel((10, 10))
            result.append([1.0, 0.0] if pixel[0] > pixel[2] else [0.0, 1.0])
        return np.asarray(result, dtype=np.float32)

    def encode_texts(self, texts):
        return np.asarray([[1.0, 0.0] if "red" in t else [0.0, 1.0] for t in texts]), [False] * len(texts)


class FakeLateEncoder:
    identity = "fixture-multivector-model-v1"

    def __init__(self):
        self.calls = 0

    def encode_images(self, images):
        result = []
        for image in images:
            self.calls += 1
            with Image.open(BytesIO(image)) as decoded:
                red = decoded.convert("RGB").getpixel((10, 10))[0] > 200
            array = np.zeros((2, 128), dtype=np.float32)
            array[0, 0 if red else 1] = 1
            array[1, 2] = 1
            result.append(array)
        return result

    def encode_query(self, query):
        array = np.zeros((2, 128), dtype=np.float32)
        array[0, 0 if "red" in query else 1] = 1
        array[1, 2] = 1
        return array

    def maxsim(self, query, vectors):
        return [(query @ doc.T).max(axis=1).sum().item() for doc in vectors]


class FakeEmbedding:
    endpoint = "http://127.0.0.1:1/v1/embeddings"
    model = "deterministic-test-only"

    def __init__(self):
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if "red" in text else [0.0, 1.0] for text in texts]


def make_project(client, title="project"):
    response = client.post("/api/projects", json={"title": title, "question": "test"})
    assert response.status_code == 201
    return response.json()["id"]


def upload_pdf(client, project_id, raw):
    return client.post(
        f"/api/projects/{project_id}/documents/upload", files={"file": ("paper.pdf", raw, "application/pdf")}
    )


@pytest.fixture
def workspace(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path))
    app.state.visual_encoder = FakeVisualEncoder()
    with TestClient(app) as client:
        yield client, app


@pytest.mark.parametrize(("image_device", "expected"), [("inherit", "cuda"), ("cpu", "cpu")])
def test_image_encoder_device_can_differ_from_document_encoder(
    workspace, monkeypatch, image_device, expected
):
    client, app = workspace
    pid = make_project(client)
    calls = []

    def visual_encoder(_directory, device):
        calls.append(device)
        return FakeVisualEncoder()

    monkeypatch.setattr("research_agent.visual_encoder.VisualEncoder", visual_encoder)
    app.state.visual_encoder = None
    app.state.settings.visual_model_dir = "fixture"
    app.state.settings.visual_device = "cuda"
    app.state.settings.image_visual_device = image_device
    response = client.get(f"/api/projects/{pid}/multimodal/status")
    assert response.status_code == 200
    assert calls == [expected]


def test_unified_retrieval_preserves_text_hybrid_and_automatically_indexes_pages(workspace):
    client, app = workspace
    pid = make_project(client)
    other = make_project(client, "different project")
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red banana method"), ((0, 0, 1), "other"))).json()
    other_doc = upload_pdf(client, other, sample_pdf(((1, 0, 0), "red outside project"))).json()
    app.state.text_retrieval.embedding = FakeEmbedding()
    app.state.colsmol_encoder = FakeLateEncoder()
    endpoint = f"/api/projects/{pid}/retrieve/unified"

    response = client.post(endpoint, json={"query": "red banana"})
    assert response.status_code == 200, response.text
    data = response.json()
    assert app.state.text_retrieval.embedding.calls > 0  # Real text pipeline invoked the embedding client.
    assert data["trace"]["text_semantic_configured"] and data["trace"]["visual_used"]
    assert "text_rerank" not in data["trace"]
    assert data["trace"]["indexed_now"]["visual"] == 2
    top = data["results"][0]
    assert top["kind"] == "page" and top["document_id"] == doc["id"] and top["page_number"] == 1
    assert top["ranks"] == {"text": 1, "visual": 1}
    assert top["quote"] == "red banana method" and top["chunk_locator"].startswith("第 1 页")
    assert all(result["document_id"] != other_doc["id"] for result in data["results"])
    assert app.state.colsmol_encoder.calls == 2

    again = client.post(endpoint, json={"query": "red banana"}).json()
    assert again["trace"]["indexed_now"]["visual"] == 0
    assert app.state.colsmol_encoder.calls == 2
    assert [r["id"] for r in again["results"]] == [r["id"] for r in data["results"]]


def test_visual_retrieval_reads_text_only_for_the_returned_page(workspace, monkeypatch):
    client, app = workspace
    app.state.colsmol_encoder = FakeLateEncoder()
    pid = make_project(client)
    raw = sample_pdf(
        ((1, 0, 0), "red candidate evidence"),
        ((0, 0, 1), "blue background"),
        ((0, 0, 1), "additional blue background"),
    )
    uploaded = upload_pdf(client, pid, raw)
    assert uploaded.status_code == 201, uploaded.text
    doc_id = uploaded.json()["id"]
    prefix = f"/api/projects/{pid}"
    for index_route in ("multimodal/colsmol/index", "multimodal/index"):
        response = client.post(f"{prefix}/{index_route}/{doc_id}")
        assert response.status_code == 200, response.text

    queries = []
    connect = app.state.store.connect

    @contextmanager
    def traced_connection():
        with connect() as conn:
            conn.set_trace_callback(queries.append)
            yield conn

    monkeypatch.setattr(app.state.store, "connect", traced_connection)
    image = base64.b64encode(image_bytes("red")).decode()
    cases = [
        ("multimodal/retrieve", {"mode": "colsmol", "query": "red"}),
        ("multimodal/retrieve", {"mode": "visual", "query": "red"}),
        ("multimodal/retrieve", {"mode": "visual", "image_base64": image}),
        ("multimodal/retrieve", {"mode": "hybrid", "image_base64": image}),
        ("retrieve/unified", {"query": "red"}),
        ("retrieve/unified", {"image_base64": image}),
        ("retrieve/unified", {"query": "red", "image_base64": image}),
    ]
    for endpoint, parameters in cases:
        queries.clear()
        response = client.post(f"{prefix}/{endpoint}", json={"limit": 1, **parameters})
        assert response.status_code == 200, response.text
        (result,) = response.json()["results"]
        assert result["id"] == f"{doc_id}:p1"
        assert result["text"].strip() == "red candidate evidence"

        page_reads = [query for query in queries if "p.text" in query]
        (candidate_read,) = page_reads
        assert "CROSS JOIN pdf_pages AS p" in candidate_read
        scope = re.search(r"json_each\('([^']+)'\)", candidate_read)
        assert scope is not None, candidate_read
        (page,) = json.loads(scope[1])
        assert page[:2] == [doc_id, 1]


def test_unified_multimodal_reranker_reads_pdf_images_before_final_limit(workspace):
    class FakeReranker:
        identity = "fixture-reranker"

        def __init__(self):
            self.inputs = []

        def predict(self, query, documents):
            self.inputs.append((query, documents))
            # The initial lexical/visual ranking favors red; the fake model favors blue.
            return [10.0 if document["image"].getpixel((10, 10))[2] > 200 else 0.0 for document in documents]

    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red"), ((0, 0, 1), "blue"))).json()
    app.state.text_retrieval.embedding = FakeEmbedding()
    app.state.colsmol_encoder = FakeLateEncoder()
    app.state.multimodal_reranker = FakeReranker()
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red", "limit": 1})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["results"][0]["id"] == f"{doc['id']}:p2"
    assert data["results"][0]["retrieval_rank"] == 2
    assert data["results"][0]["rerank_score"] == 10
    assert data["results"][0]["ranks"]["visual"] == 2
    assert data["trace"]["multimodal_rerank"]["candidates"] == 2
    assert data["trace"]["multimodal_rerank"]["page_candidates"] == 2
    query, documents = app.state.multimodal_reranker.inputs[0]
    assert query == {"text": "red"}
    assert all(isinstance(item["image"], Image.Image) for item in documents)


def test_gpu_handoff_waits_for_sleep_and_releases_models(tmp_path, monkeypatch):
    events = []
    idle = iter([False, True, True, True, True])

    def handler(request):
        assert request.url == "http://127.0.0.1:8894/props"
        assert "Authorization" not in request.headers
        sleeping = next(idle, None)
        if sleeping is None:
            return httpx.Response(404)
        events.append("idle" if sleeping else "busy")
        return httpx.Response(200, json={"is_sleeping": sleeping})

    class Reranker:
        device = "cuda:0"
        identity = "fixture"

        def predict(self, query, documents):
            assert events[-1] == "idle"
            events.append("rerank")
            if events.count("rerank") == 2:
                raise RuntimeError("simulated inference failure")
            return [1.0] * len(documents)

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        local_answer_base_url="http://127.0.0.1:8894/v1",
        local_answer_model_name="fixture",
        local_answer_share_gpu=True,
        multimodal_reranker_path="fixture",
    )
    app = create_app(settings, ModelClient(settings, transport=httpx.MockTransport(handler)))
    cuda = SimpleNamespace(empty_cache=lambda: events.append("release"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr("research_agent.multimodal_reranker.QwenVLReranker", lambda *a, **k: Reranker())
    encoder = FakeLateEncoder()
    encoder.device = "cuda"
    encoder.model = SimpleNamespace(to=events.append)
    app.state.colsmol_encoder = encoder
    cpu = FakeVisualEncoder()
    cpu.device = "cpu"
    app.state.visual_encoder = cpu
    with TestClient(app) as client:
        pid = make_project(client)
        upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red")))
        for expected in ("completed", "failed"):
            response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red"})
            assert response.json()["trace"]["multimodal_rerank"]["status"] == expected
            assert app.state.multimodal_reranker is None
            assert app.state.visual_encoder is cpu
            assert events[-1] == "release"
        blocked = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red"})
        assert blocked.status_code == 503
        assert "显存" in blocked.json()["detail"]
    assert events[:6] == ["busy", "idle", "cuda", "cpu", "release", "idle"]
    assert events.count("cuda") == events.count("rerank") == 2


def test_unified_retrieval_uses_authenticated_remote_reranking(workspace):
    from research_agent.reranker_service import make_server

    class RemoteModel:
        def predict(self, query, documents):
            assert query == {"text": "red"}
            return [10.0 if item["image"].getpixel((10, 10))[2] > 200 else 0.0 for item in documents]

    token = "fixture-only-test-token"
    server = make_server(RemoteModel(), token, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client, app = workspace
        app.state.settings.multimodal_reranker_url = f"http://127.0.0.1:{server.server_port}"
        from pydantic import SecretStr

        app.state.settings.multimodal_reranker_token = SecretStr(token)
        app.state.colsmol_encoder = FakeLateEncoder()
        pid = make_project(client)
        doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red"), ((0, 0, 1), "blue"))).json()
        response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red", "limit": 1})
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["results"][0]["id"] == f"{doc['id']}:p2"
        assert data["trace"]["multimodal_rerank"]["status"] == "completed"
        assert data["trace"]["multimodal_rerank_remote"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_multimodal_reranker_handles_image_queries(workspace):
    class FakeReranker:
        identity = "fixture-reranker"

        def predict(self, query, documents):
            assert query["image"].getpixel((0, 0)) == (255, 0, 0)
            assert "text" not in query
            return [1.0] * len(documents)

    client, app = workspace
    pid = make_project(client)
    upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red")))
    app.state.multimodal_reranker = FakeReranker()
    encoded = base64.b64encode(image_bytes((255, 0, 0))).decode()
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"image_base64": encoded})
    assert response.status_code == 200, response.text
    assert response.json()["trace"]["multimodal_rerank"]["status"] == "completed"


def test_reranking_uses_a_larger_candidate_window_than_final_limit(workspace):
    class FakeReranker:
        identity = "fixture-reranker"

        def predict(self, query, documents):
            assert len(documents) == 2
            return [0.0, 1.0]

    client, app = workspace
    app.state.settings.model_name = "fixture"
    app.state.settings.model_allow_no_key = True
    app.state.colsmol_encoder = FakeLateEncoder()
    app.state.multimodal_reranker = FakeReranker()
    pid = make_project(client)
    upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red"), ((0, 0, 1), "blue")))
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red", "limit": 1})
    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["page_number"] == 2


@pytest.mark.parametrize("scores", [[float("nan")], [], [1.0, 2.0]])
def test_invalid_multimodal_reranker_scores_leave_original_order_and_warn(workspace, scores):
    class BadReranker:
        identity = "bad-model"

        def predict(self, query, documents):
            return scores

    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red"))).json()
    app.state.colsmol_encoder = FakeLateEncoder()
    app.state.multimodal_reranker = BadReranker()
    response = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["results"][0]["id"] == f"{doc['id']}:p1"
    assert body["trace"]["multimodal_rerank"]["status"] == "failed"
    assert any("多模态重排未完成" in item and "保留原检索排序" in item for item in body["trace"]["warnings"])


def test_unified_fusion_deduplicates_page_text_and_does_not_invent_page_mappings():
    from research_agent.unified_retrieval import fuse_results

    pages = [
        {
            "id": "d:p1",
            "document_id": "d",
            "page_number": 1,
            "title": "doc",
            "text": "a b",
            "locator": "第 1 页",
        }
    ]
    chunks = [
        {"id": "a", "document_id": "d", "title": "doc", "text": "a", "locator": "第 1 页 · 字符 1–1"},
        {
            "id": "duplicate-a",
            "document_id": "d",
            "title": "doc",
            "text": "a",
            "locator": "第 1 页 · 字符 2–2",
        },
        {"id": "b", "document_id": "d", "title": "doc", "text": "b", "locator": "第 1 页 · 字符 3–3"},
        {"id": "c", "document_id": "d", "title": "doc", "text": "c", "locator": "正文 · 字符 4–4"},
        {"id": "d", "document_id": "d", "title": "doc", "text": "d", "locator": "第 1 页 · 字符 5–5"},
        {"id": "e", "document_id": "d", "title": "doc", "text": "e", "locator": "第 1 页 · 字符 6–6"},
    ]
    result = fuse_results(chunks, pages, [{"id": "d:p1"}, {"id": "foreign:p1"}], [], limit=8)
    assert [item["id"] for item in result] == ["d:p1", "chunk:c"]
    assert result[0]["ranks"] == {"text": 1, "visual": 1}
    assert result[0]["quote"] == "a" and result[0]["chunk_id"] == "a"
    assert [excerpt["chunk_id"] for excerpt in result[0]["text_evidence"]] == ["a", "b", "d"]
    assert result[0]["score"] == pytest.approx(2 / 61)
    assert result[1]["ranks"] == {"text": 2}


def test_unified_image_query_and_explicit_degradation(workspace):
    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red method"))).json()
    endpoint = f"/api/projects/{pid}/retrieve/unified"
    assert client.post(endpoint, json={"image_base64": "bad"}).status_code == 422
    assert app.state.visual_encoder.image_calls == 0
    encoded = base64.b64encode(image_bytes((255, 0, 0))).decode()
    result = client.post(endpoint, json={"image_base64": encoded}).json()
    assert result["trace"]["image_used"]
    assert result["trace"]["indexed_now"]["image"] == 1
    assert result["results"][0]["document_id"] == doc["id"]
    assert result["results"][0]["ranks"] == {"image": 1}
    # With no configured models, report exactly what was skipped.
    result = client.post(endpoint, json={"query": "red"}).json()
    assert any("词面匹配" in warning for warning in result["trace"]["warnings"])
    assert any("视觉模型未启用" in warning for warning in result["trace"]["warnings"])


def test_unified_failed_embedding_does_not_silently_claim_hybrid(workspace):
    from research_agent.semantic import EmbeddingError

    class BrokenEmbedding(FakeEmbedding):
        async def embed(self, texts):
            raise EmbeddingError("文字向量服务不可用")

    client, app = workspace
    pid = make_project(client)
    upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red method")))
    app.state.text_retrieval.embedding = BrokenEmbedding()
    app.state.colsmol_encoder = FakeLateEncoder()
    result = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red"})
    assert result.status_code == 503
    assert "文字向量服务不可用" in result.json()["detail"]
    assert app.state.colsmol_encoder.calls == 0


def test_unified_visual_scoring_streams_multiple_batches_without_changing_ranks(workspace):
    class CountingEncoder(FakeLateEncoder):
        def __init__(self):
            super().__init__()
            self.batch_sizes = []

        def maxsim(self, query, vectors):
            self.batch_sizes.append(len(vectors))
            return super().maxsim(query, vectors)

    client, app = workspace
    pid = make_project(client)
    pages = [((1, 0, 0) if page % 2 else (0, 0, 1), f"red marker {page}") for page in range(1, 19)]
    doc = upload_pdf(client, pid, sample_pdf(*pages)).json()
    encoder = CountingEncoder()
    app.state.colsmol_encoder = encoder
    result = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red", "limit": 20})
    assert result.status_code == 200
    body = result.json()
    assert encoder.batch_sizes == [8, 8, 2]
    ids = sorted(
        (f"{doc['id']}:p{page}" for page in range(1, 19)),
        key=lambda page_id: (-(2 if int(page_id.split(":p")[1]) % 2 else 1), page_id),
    )
    expected_ranks = {page_id: rank for rank, page_id in enumerate(ids, 1)}
    assert len(body["results"]) == 18
    assert all(item["ranks"]["visual"] == expected_ranks[item["id"]] for item in body["results"])


def test_unified_validates_visual_query_before_indexing(workspace):
    class RejectingEncoder(FakeLateEncoder):
        def encode_query(self, query):
            raise ValueError("问题超过模型长度限制")

    client, app = workspace
    pid = make_project(client)
    upload_pdf(client, pid, sample_pdf(((1, 0, 0), "red method")))
    app.state.colsmol_encoder = RejectingEncoder()
    result = client.post(f"/api/projects/{pid}/retrieve/unified", json={"query": "red"})
    assert result.status_code == 422
    assert "长度限制" in result.json()["detail"]
    assert app.state.colsmol_encoder.calls == 0


def test_unified_search_uses_the_original_query_without_a_generation_call(workspace, monkeypatch):
    class CountingLate(FakeLateEncoder):
        def __init__(self):
            super().__init__()
            self.queries = []

        def encode_query(self, query):
            self.queries.append(query)
            return super().encode_query(query)

    client, app = workspace
    pid = make_project(client)
    upload_pdf(
        client,
        pid,
        sample_pdf(((1, 0, 0), "red RiverModel uses Lumen."), ((0, 0, 1), "Lumen on GraniteBench.")),
    )
    app.state.settings.model_name = "fixture"
    app.state.settings.model_allow_no_key = True
    app.state.colsmol_encoder = CountingLate()

    async def unexpected_model_call(*args, **kwargs):
        pytest.fail("检索不应调用生成模型")

    monkeypatch.setattr("research_agent.llm.ModelClient.structured", unexpected_model_call)
    encoded = base64.b64encode(image_bytes((255, 0, 0))).decode()
    response = client.post(
        f"/api/projects/{pid}/retrieve/unified", json={"query": "red", "image_base64": encoded}
    )
    assert response.status_code == 200, response.text
    value = response.json()
    assert "multi_round" not in value["trace"]
    assert app.state.colsmol_encoder.queries == ["red"]
    assert app.state.colsmol_encoder.calls == 2  # Two PDF pages.
    assert app.state.visual_encoder.image_calls == 3  # Two PDF pages and one query image.
    assert value["trace"]["indexed_now"] == {"visual": 2, "image": 2}


def test_pdf_original_atomic_dedup_and_project_isolation(workspace):
    client, app = workspace
    first = make_project(client)
    second = make_project(client, "other")
    red = sample_pdf(((1, 0, 0), "same original text"))
    blue = sample_pdf(((0, 0, 1), "same original text"))
    # Equal extracted text with different graphics must never silently share a PDF.
    red_doc = upload_pdf(client, first, red).json()
    assert upload_pdf(client, first, red).json()["id"] == red_doc["id"]
    blue_doc = upload_pdf(client, first, blue).json()
    assert blue_doc["id"] != red_doc["id"]
    assert app.state.store.pdf_asset(first, red_doc["id"], include_data=True)["pdf"] == red
    assert app.state.store.pdf_asset(first, blue_doc["id"], include_data=True)["pdf"] == blue
    original_url = f"/api/projects/{first}/documents/{red_doc['id']}/original"
    assert client.get(original_url).content == red
    assert client.get(original_url.replace(first, second)).status_code == 404
    backup = client.get(f"/api/projects/{first}/export").json()
    copies = {
        item["document_id"]: base64.b64decode(item["content_base64"]) for item in backup["pdf_originals"]
    }
    assert copies == {red_doc["id"]: red, blue_doc["id"]: blue}
    url = f"/api/projects/{first}/documents/{red_doc['id']}/pages/1/image"
    response = client.get(url)
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    with Image.open(BytesIO(response.content)) as img:
        assert img.convert("RGB").getpixel((10, 10))[0] > 200
    assert client.get(url.replace(first, second)).status_code == 404
    assert client.get(url.replace("/1/image", "/2/image")).status_code == 422


def test_rejects_new_image_only_pdf_but_legacy_visual_index_still_works(workspace):
    from research_agent.documents import add_document, parse_document

    client, app = workspace
    pid = make_project(client)
    raw = sample_pdf(((1, 0, 0), ""))
    scan = upload_pdf(client, pid, raw)
    assert scan.status_code == 422
    assert "OCR" in scan.json()["detail"]
    assert app.state.store.list(pid, "document") == []

    parsed = parse_document("legacy.pdf", raw, allow_image_only=True)
    doc = add_document(
        app.state.store,
        pid,
        {"title": parsed.title, "content": parsed.content, "kind": parsed.kind, "metadata": parsed.metadata},
        pdf_data=parsed.pdf_data,
        pdf_pages=parsed.pdf_pages,
    )
    assert app.state.store.list(pid, "chunk") == []
    assert client.post(f"/api/projects/{pid}/multimodal/index/{doc['id']}").status_code == 200
    result = client.post(
        f"/api/projects/{pid}/multimodal/retrieve", json={"query": "red", "mode": "visual"}
    ).json()
    assert result["results"][0]["document_id"] == doc["id"]
    assert result["results"][0]["text"] == ""


def test_imported_pdf_url_preserves_original_and_page_locations(workspace, monkeypatch):
    from research_agent.documents import parse_document

    client, app = workspace
    pid = make_project(client)
    raw = sample_pdf(((1, 0, 0), "Introduction"), ((0, 0, 1), "Zirconium results"))

    async def fetched(url):
        return parse_document("paper.pdf", raw)

    monkeypatch.setattr("research_agent.sources.fetch_document", fetched)
    response = client.post(f"/api/projects/{pid}/documents/import", json={"url": "https://example.org/p.pdf"})
    assert response.status_code == 201, response.text
    document_id = response.json()["id"]
    original = client.get(f"/api/projects/{pid}/documents/{document_id}/original")
    assert original.status_code == 200
    assert original.content == raw
    hit = client.post(f"/api/projects/{pid}/retrieve", json={"query": "zirconium"}).json()["results"][0]
    assert hit["document_id"] == document_id
    assert hit["locator"].startswith("第 2 页")


def test_real_fusion_of_page_text_and_visual_rankings_and_image_query(workspace):
    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "banana method"), ((0, 0, 1), "other"))).json()
    root = f"/api/projects/{pid}/multimodal"
    assert client.post(f"{root}/index/{doc['id']}").json()["indexed_now"] == 2
    assert client.post(f"{root}/index/{doc['id']}").json()["already_indexed"] == 2
    assert app.state.visual_encoder.image_calls == 2
    result = client.post(f"{root}/retrieve", json={"query": "red banana", "mode": "hybrid"}).json()
    assert set(result["trace"]["channels"]) == {"lexical", "text_to_image"}
    top = result["results"][0]
    assert top["page_number"] == 1
    assert top["ranks"]["lexical"] == top["ranks"]["text_to_image"] == 1
    assert top["score"] == pytest.approx(2 / 61)
    image = base64.b64encode(image_bytes("blue")).decode()
    by_image = client.post(f"{root}/retrieve", json={"image_base64": image, "mode": "visual"}).json()
    assert by_image["results"][0]["page_number"] == 2
    assert by_image["trace"]["channels"] == ["image_to_image"]


def test_partial_index_is_explicit_and_recovers_without_overwriting(workspace):
    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "first"), ((0, 0, 1), "second"))).json()
    encoder = app.state.visual_encoder
    encoder.fail_at = 2
    with pytest.raises(RuntimeError, match="injected failure"):
        client.post(f"/api/projects/{pid}/multimodal/index/{doc['id']}")
    status = client.get(f"/api/projects/{pid}/multimodal/status").json()
    assert status["documents"][0]["indexed_pages"] == 1
    result = client.post(
        f"/api/projects/{pid}/multimodal/retrieve", json={"query": "red", "mode": "visual"}
    ).json()
    assert any("1/2" in item for item in result["trace"]["warnings"])
    encoder.fail_at = None
    resumed = client.post(f"/api/projects/{pid}/multimodal/index/{doc['id']}").json()
    assert resumed["already_indexed"] == 1 and resumed["indexed_now"] == 1


def test_malformed_image_and_missing_model_do_not_silently_fallback(tmp_path):
    app = create_app(Settings(_env_file=None, data_dir=tmp_path))
    with TestClient(app) as client:
        pid = make_project(client)
        upload_pdf(client, pid, sample_pdf(((1, 0, 0), "banana")))
        root = f"/api/projects/{pid}/multimodal/retrieve"
        assert client.post(root, json={"query": "banana", "mode": "hybrid"}).status_code == 503
        assert client.post(root, json={"query": "banana", "mode": "lexical"}).status_code == 200
        app.state.visual_encoder = FakeVisualEncoder()
        assert client.post(root, json={"image_base64": "not base64", "mode": "visual"}).status_code == 422
        assert client.post(root, json={"image_base64": base64.b64encode(b"bad").decode()}).status_code == 422


def test_corrupt_index_fails_closed_and_reindex_repairs(workspace):
    client, app = workspace
    pid = make_project(client)
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "original"))).json()
    root = f"/api/projects/{pid}/multimodal"
    assert client.post(f"{root}/index/{doc['id']}").status_code == 200
    with app.state.store.connect() as conn:
        conn.execute(
            "UPDATE visual_page_vectors SET vector_json=? WHERE project_id=? AND document_id=?",
            ("[1.0]", pid, doc["id"]),
        )
    response = client.post(f"{root}/retrieve", json={"query": "red", "mode": "visual"})
    assert response.status_code == 503
    assert client.post(f"{root}/index/{doc['id']}").json()["indexed_now"] == 1
    assert client.post(f"{root}/retrieve", json={"query": "red", "mode": "visual"}).status_code == 200


def test_large_pdf_backup_can_export_text_and_download_original(workspace, monkeypatch):
    client, _app = workspace
    pid = make_project(client)
    raw = sample_pdf(((1, 0, 0), "backup evidence"))
    doc = upload_pdf(client, pid, raw).json()
    monkeypatch.setattr("research_agent.api.MAX_BACKUP_PDF_BYTES", 1)
    assert client.get(f"/api/projects/{pid}/export").status_code == 422
    text_backup = client.get(f"/api/projects/{pid}/export?include_pdf=false").json()
    assert text_backup["pdf_originals"] == [] and text_backup["pdf_originals_included"] is False
    assert text_backup["documents"][0]["id"] == doc["id"]
    assert client.get(f"/api/projects/{pid}/documents/{doc['id']}/original").content == raw


def test_multivector_index_maxsim_provenance_and_corruption(workspace):
    client, app = workspace
    app.state.colsmol_encoder = FakeLateEncoder()
    pid = make_project(client)
    other = make_project(client, "other")
    doc = upload_pdf(client, pid, sample_pdf(((1, 0, 0), "first"), ((0, 0, 1), "second"))).json()
    root = f"/api/projects/{pid}/multimodal"
    indexed = client.post(f"{root}/colsmol/index/{doc['id']}")
    assert indexed.status_code == 200 and indexed.json()["indexed_now"] == 2
    assert client.post(f"{root}/colsmol/index/{doc['id']}").json()["already_indexed"] == 2
    assert app.state.colsmol_encoder.calls == 2
    status = client.get(f"{root}/status").json()
    assert status["colsmol_loaded"] and status["documents"][0]["late_indexed_pages"] == 2
    result = client.post(f"{root}/retrieve", json={"query": "red", "mode": "colsmol"})
    assert result.status_code == 200
    assert result.json()["trace"]["channels"] == ["colsmol"]
    assert result.json()["results"][0]["page_number"] == 1
    assert result.json()["results"][0]["score"] == pytest.approx(2.0)
    assert client.post(f"/api/projects/{other}/multimodal/colsmol/index/{doc['id']}").status_code == 404
    assert (
        client.post(f"{root}/retrieve", json={"image_base64": "YWJj", "mode": "colsmol"}).status_code == 422
    )
    with app.state.store.connect() as conn:
        conn.execute(
            "UPDATE visual_page_multivectors SET compressed_vectors=? WHERE project_id=? AND document_id=? AND page_number=1",
            (b"corrupt", pid, doc["id"]),
        )
    assert client.post(f"{root}/retrieve", json={"query": "red", "mode": "colsmol"}).status_code == 503
    repaired = client.post(f"{root}/colsmol/index/{doc['id']}").json()
    assert repaired["indexed_now"] == 1 and repaired["already_indexed"] == 1
