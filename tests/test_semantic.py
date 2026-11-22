import asyncio
import json

import httpx
import pytest
import respx

from research_agent.learning.evaluate_corpus import retrieval_policy
from research_agent.learning.model import LinearRanker
from research_agent.retrieval import feature_rows, rank_pool
from research_agent.semantic import (
    AsyncEmbeddingClient,
    EmbeddingError,
    cached_embeddings,
    hybrid_retrieve,
    retrieve_pool,
)


def chunk(key, text):
    return {
        "id": key,
        "document_id": "source-" + key,
        "title": "source",
        "text": text,
        "locator": "原始片段 1",
    }


def response(vectors):
    return httpx.Response(
        200, json={"data": [{"index": index, "embedding": vector} for index, vector in enumerate(vectors)]}
    )


def test_hybrid_semantic_retrieves_without_lexical_match_and_caches(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "tiny-test", "secret-token")
    chunks = [chunk("cat", "feline animals"), chunk("sql", "database index")]
    with respx.mock as router:
        route = router.post("https://embed.example/v1/embeddings").mock(
            return_value=response([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
        )
        first = asyncio.run(hybrid_retrieve("cats", chunks, client, 2, tmp_path))
        second = asyncio.run(hybrid_retrieve("cats", chunks, client, 2, tmp_path))
        assert route.call_count == 1
        assert first == second
        assert first[0]["id"] == "cat"
        assert first[0]["text"] == "feline animals"
        assert first[0]["locator"] == "原始片段 1"
        assert first[0]["bm25_score"] == 0
        request = json.loads(route.calls[0].request.content)
        assert request["model"] == "tiny-test"
        assert request["encoding_format"] == "float"
    assert all("secret-token" not in path.read_text() for path in tmp_path.glob("*.json"))
    assert all("feline animals" not in path.read_text() for path in tmp_path.glob("*.json"))


def test_unconfigured_does_not_create_cache_or_call_network(tmp_path):
    cache = tmp_path / "no-cache"
    with respx.mock(assert_all_called=False) as router:
        result = asyncio.run(hybrid_retrieve("index", [chunk("a", "database index")], None, 1, cache))
        assert result[0]["id"] == "a"
        assert not router.calls
    assert not cache.exists()


def test_cache_isolated_by_model_and_endpoint_and_accepts_reordered_response(tmp_path):
    with respx.mock as router:
        route = router.post("https://embed.example/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0, 2]},
                        {"index": 0, "embedding": [3, 0]},
                    ]
                },
            )
        )
        other = router.post("https://other.example/v1/embeddings").mock(
            return_value=response([[1, 0], [0, 1]])
        )
        for base, model in [
            ("https://embed.example/v1", "one"),
            ("https://embed.example/v1", "two"),
            ("https://other.example/v1", "one"),
        ]:
            result = asyncio.run(
                cached_embeddings(["first", "second"], AsyncEmbeddingClient(base, model), tmp_path)
            )
            assert result == [[1.0, 0.0], [0.0, 1.0]]
        assert route.call_count == 2
        assert other.call_count == 1
    assert len(list(tmp_path.glob("*.json"))) == 6


def test_long_text_embedding_is_sent_in_smaller_batches_and_cached(tmp_path):
    from research_agent.long_text_embeddings import LONG_MODEL_ID

    client = AsyncEmbeddingClient("http://localhost:8910/v1", LONG_MODEL_ID)
    requests = []

    def respond(request):
        texts = json.loads(request.content)["input"]
        requests.append(texts)
        return response([[1, 0] for _ in texts])

    texts = [f"文档 {index}" for index in range(19)]
    with respx.mock as router:
        router.post(client.endpoint).mock(side_effect=respond)
        assert len(asyncio.run(cached_embeddings(texts, client, tmp_path))) == 19
        assert len(asyncio.run(cached_embeddings(texts, client, tmp_path))) == 19
    assert list(map(len, requests)) == [8, 8, 3]


@pytest.mark.parametrize(
    "vectors",
    [
        [[1, 0], [1, 0, 0]],
        [[0, 0], [1, 0]],
        [[1, 0], [float("nan"), 0]],
        [[1, 0], [True, 0]],
        [[1, 0], [float("inf"), 0]],
    ],
)
def test_invalid_embedding_values_or_dimensions_fail(vectors):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    # Use literal JSON because httpx's JSON encoder correctly rejects NaN itself.
    payload = json.dumps({"data": [{"index": i, "embedding": value} for i, value in enumerate(vectors)]})
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=httpx.Response(200, text=payload))
        with pytest.raises(EmbeddingError):
            asyncio.run(client.embed(["one", "two"]))


@pytest.mark.parametrize(
    "body",
    [
        {"data": []},
        {"data": [{"index": 1, "embedding": [1]}]},
        {"data": [{"index": True, "embedding": [1]}]},
        {"data": [{"embedding": [1]}]},
    ],
)
def test_invalid_api_shape_fails(body):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=httpx.Response(200, json=body))
        with pytest.raises(EmbeddingError):
            asyncio.run(client.embed(["one"]))


def test_api_failure_message_does_not_expose_secret_and_no_fallback(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test", "private-key")
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=httpx.Response(401, text="private-key rejected"))
        with pytest.raises(EmbeddingError, match="HTTP 401") as error:
            asyncio.run(hybrid_retrieve("index", [chunk("a", "index")], client, 1, tmp_path))
    assert "private-key" not in str(error.value)


def test_local_long_text_invalid_input_gives_safe_actionable_error():
    from research_agent.long_text_embeddings import LONG_MODEL_ID

    client = AsyncEmbeddingClient("http://localhost:8910/v1", LONG_MODEL_ID)
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=httpx.Response(400, text="private-key"))
        with pytest.raises(EmbeddingError, match="窗口上限") as error:
            asyncio.run(client.embed(["content"]))
    assert "private-key" not in str(error.value)


def test_cached_dimensions_cannot_be_mixed(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock as router:
        route = router.post(client.endpoint)
        route.mock(return_value=response([[1, 0]]))
        asyncio.run(cached_embeddings(["old"], client, tmp_path))
        route.mock(return_value=response([[1, 0, 0]]))
        with pytest.raises(EmbeddingError, match="维度"):
            asyncio.run(cached_embeddings(["old", "new"], client, tmp_path))


def test_corrupt_cache_rejected(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=response([[1, 0]]))
        asyncio.run(cached_embeddings(["sample"], client, tmp_path))
    next(tmp_path.glob("*.json")).write_text('{"model":"wrong"}', encoding="utf-8")
    with pytest.raises(EmbeddingError, match="身份"):
        asyncio.run(cached_embeddings(["sample"], client, tmp_path))


def test_linear_reranking_keeps_semantic_only_evidence(tmp_path):
    path = tmp_path / "ranker.json"
    LinearRanker((0.0,) * 6).save(path)
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=response([[1, 0], [1, 0]]))
        result = asyncio.run(
            hybrid_retrieve("cats", [chunk("a", "feline")], client, 1, tmp_path / "cache", str(path))
        )
    assert result[0]["id"] == "a"
    assert result[0]["retrieval_method"] == "hybrid_rrf_linear"
    assert result[0]["text"] == "feline"


def test_legacy_linear_model_accepts_maximum_display_limit(tmp_path):
    path = tmp_path / "v1.json"
    LinearRanker((0.0,) * 6).save(path)
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock as router:
        router.post(client.endpoint).mock(return_value=response([[1, 0], [1, 0]]))
        result = asyncio.run(
            hybrid_retrieve("cats", [chunk("a", "feline")], client, 100, tmp_path / "cache", str(path))
        )
    assert result[0]["id"] == "a"


def test_legacy_hybrid_features_keep_fused_pool_statistics(tmp_path):
    path = tmp_path / "v1.json"
    model = LinearRanker((1, 0, 0, 0, 0, 0))
    model.save(path)
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    relevant = [chunk("a", "cache evidence"), chunk("b", "working memory")]
    chunks = relevant + [chunk(f"noise-{i}", "unrelated text") for i in range(25)]
    with respx.mock as router:
        router.post(client.endpoint).mock(
            # Repeated distractor text is embedded only once by the cache.
            return_value=response([[1, 0], [1, 0], [0.8, 0.2], [-1, 0]])
        )
        actual = asyncio.run(hybrid_retrieve("cache", chunks, client, 2, tmp_path / "cache", str(path)))
    _, old_features = feature_rows("cache", relevant)
    _, corpus_features = feature_rows("cache", chunks)
    assert {row["id"] for row in actual} == {"a", "b"}
    assert actual[0]["score"] == model.score(old_features[0])
    assert actual[0]["score"] != model.score(corpus_features[0])


@pytest.mark.parametrize(
    "url", ["file:///secrets", "https://user:pass@example.com", "https://x.test/?key=abc"]
)
def test_config_does_not_accept_credentials_in_url(url):
    with pytest.raises(ValueError):
        AsyncEmbeddingClient(url, "test")


def test_joint_online_and_offline_share_features_scores_and_fixed_pool(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "versioned-test", "private-key")
    model_path = tmp_path / "model.json"
    weights = [0.0] * 13
    weights[6], weights[8], weights[9] = 2.0, 0.2, -0.1
    model = LinearRanker(tuple(weights), metadata={"retrieval": retrieval_policy(client)}, version=2)
    model.save(model_path)
    chunks = [chunk("a", "cache literal"), chunk("b", "working memory"), chunk("c", "unrelated")]
    with respx.mock as router:
        route = router.post(client.endpoint).mock(return_value=response([[1, 0], [0.3, 0.7], [1, 0], [0, 1]]))
        pool = asyncio.run(retrieve_pool("cache", chunks, client, tmp_path / "cache"))
        expected = rank_pool(pool, 3, "linear", model, 40)
        actual = asyncio.run(hybrid_retrieve("cache", chunks, client, 3, tmp_path / "cache", str(model_path)))
        top = asyncio.run(hybrid_retrieve("cache", chunks, client, 1, tmp_path / "cache", str(model_path)))
        assert actual == expected
        assert top == actual[:1]
        assert actual[0]["id"] == "b"
        assert actual[0]["bm25_score"] == 0
        assert route.call_count == 1
    assert "private-key" not in model_path.read_text()


@pytest.mark.parametrize("client", [None, AsyncEmbeddingClient("https://embed.example/v1", "wrong-model")])
def test_joint_embedding_mismatch_fails_before_network_or_cache(tmp_path, client):
    expected = AsyncEmbeddingClient("https://embed.example/v1", "training-model")
    model_path = tmp_path / "model.json"
    LinearRanker((0.0,) * 13, metadata={"retrieval": retrieval_policy(expected)}, version=2).save(model_path)
    with respx.mock(assert_all_called=False) as router:
        with pytest.raises(EmbeddingError, match="指纹"):
            asyncio.run(
                hybrid_retrieve(
                    "query", [chunk("a", "query")], client, 1, tmp_path / "cache", str(model_path)
                )
            )
        assert not router.calls
    assert not (tmp_path / "cache").exists()


def test_invalid_candidate_policy_fails_before_paid_embedding_call(tmp_path):
    client = AsyncEmbeddingClient("https://embed.example/v1", "test")
    with respx.mock(assert_all_called=False) as router:
        with pytest.raises(ValueError, match="candidate_limit"):
            asyncio.run(retrieve_pool("query", [chunk("a", "query")], client, tmp_path, candidate_limit=0))
        assert not router.calls
