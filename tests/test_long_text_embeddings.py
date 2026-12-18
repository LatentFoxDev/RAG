import asyncio
import threading

import httpx
import pytest

from research_agent.local_embeddings import MODEL_ID, create_server
from research_agent.long_text_embeddings import (
    LONG_MODEL_ID,
    WindowLimitError,
    encode_long_texts,
    make_windows,
)
from research_agent.semantic import AsyncEmbeddingClient, _cache_identity


class CharacterTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False, "truncation": False, "return_offsets_mapping": True}
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Encoder:
    tokenizer = CharacterTokenizer()

    def __init__(self):
        self.received = []

    def encode(self, texts, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings and not show_progress_bar
        self.received.extend(texts)
        # Emulate the original model's first-126-content-token limit.
        return [[0.0, 1.0] if "尾" in t[:126] else [1.0, 0.0] for t in texts]


@pytest.fixture
def service():
    encoder = Encoder()
    server = create_server(0, encoder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", encoder
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_original_short_text_vector_is_unchanged_and_cache_identity_is_separate(service):
    base, _ = service
    old = AsyncEmbeddingClient(base + "/v1", MODEL_ID)
    new = AsyncEmbeddingClient(base + "/v1", LONG_MODEL_ID)
    assert asyncio.run(old.embed(["短文本"])) == asyncio.run(new.embed(["短文本"]))
    assert _cache_identity(old, "短文本") != _cache_identity(new, "短文本")


def test_tail_contributes_and_original_id_still_truncates(service):
    base, encoder = service
    text = "甲" * 300 + "尾"
    old = AsyncEmbeddingClient(base + "/v1", MODEL_ID)
    long = AsyncEmbeddingClient(base + "/v1", LONG_MODEL_ID)
    old_vector = asyncio.run(old.embed([text]))[0]
    new_vector = asyncio.run(long.embed([text]))[0]
    assert old_vector == [1.0, 0.0]
    assert new_vector[1] > 0
    assert any("尾" in window for window in encoder.received[1:])
    assert all(len(window) <= 126 for window in encoder.received[1:])


def test_windows_cover_start_and_end_with_overlap():
    text = "开" + "中" * 300 + "尾"
    windows = make_windows(text, CharacterTokenizer())
    assert windows[0][0].startswith("开") and windows[-1][0].endswith("尾")
    assert windows[0][0][-16:] == windows[1][0][:16]


def test_over_limit_is_explicit_and_does_not_run_model(service):
    base, encoder = service
    res = httpx.post(
        base + "/v1/embeddings", json={"model": LONG_MODEL_ID, "input": ["甲" * 9000]}, trust_env=False
    )
    assert res.status_code == 400
    assert "64" in res.json()["detail"]
    assert encoder.received == []


def test_zero_window_vector_is_rejected():
    class ZeroEncoder(Encoder):
        def encode(self, texts, normalize_embeddings, show_progress_bar):
            return [[0.0, 0.0] for _ in texts]

    with pytest.raises(ValueError, match="零向量"):
        encode_long_texts(ZeroEncoder(), ["甲" * 300])
    server = create_server(0, ZeroEncoder())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        response = httpx.post(
            base + "/v1/embeddings", json={"model": LONG_MODEL_ID, "input": ["甲" * 300]}, trust_env=False
        )
        assert response.status_code == 500
        assert "零向量" in response.json()["detail"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_tokenizer_offset_and_batch_limits():
    class BrokenTokenizer(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            return {"offset_mapping": [(0, len(text) + 1)]}

    with pytest.raises(WindowLimitError, match="位置"):
        make_windows("abc", BrokenTokenizer())
    with pytest.raises(WindowLimitError, match="1024"):
        encode_long_texts(Encoder(), ["甲" * 2000] * 64)


def test_sixty_four_long_documents_use_bounded_inference_microbatches():
    class CountingEncoder(Encoder):
        def __init__(self):
            super().__init__()
            self.sizes = []

        def encode(self, texts, normalize_embeddings, show_progress_bar):
            self.sizes.append(len(texts))
            return super().encode(texts, normalize_embeddings, show_progress_bar)

    encoder = CountingEncoder()
    vectors = encode_long_texts(encoder, ["甲" * 899 + "尾"] * 64)
    assert len(vectors) == 64
    assert all(vector[1] > 0 for vector in vectors)
    assert max(encoder.sizes) <= 16
