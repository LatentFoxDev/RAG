import copy
import json

import pytest

from research_agent.learning.model import FEATURE_NAMES, JOINT_FEATURE_NAMES, LinearRanker, load_ranker
from research_agent.retrieval import candidate_pool, feature_rows, rank_chunks, rank_pool, tokenize


def chunk(row_id, text, title="资料"):
    return {"id": row_id, "document_id": "doc-" + row_id, "title": title, "text": text, "locator": "第 1 段"}


def test_chinese_retrieval_preserves_exact_evidence_and_ids():
    chunks = [
        chunk("b", "网络协议处理连接和数据传输。"),
        chunk("a", "数据库索引使用 B+ 树定位记录。", "数据库索引"),
    ]
    before = copy.deepcopy(chunks)
    result = rank_chunks("数据库索引", chunks)
    assert result[0]["id"] == "a"
    assert result[0]["text"] == chunks[1]["text"]
    assert result[0]["document_id"] == "doc-a"
    assert result[0]["locator"] == "第 1 段"
    assert result[0]["score"] > 0
    assert chunks == before


def test_mixed_language_unicode_and_cjk_bigrams():
    tokens = tokenize("ＧＰＵ训练：Cache_优化 中文")
    assert {"gpu", "训", "训练", "cache", "优化", "中文"} <= set(tokens)
    assert rank_chunks("gpu训练", [chunk("a", "GPU训练消耗显存。")])[0]["id"] == "a"


def test_no_evidence_is_returned_for_empty_or_unmatched_query():
    chunks = [chunk("a", "数据库索引")]
    assert rank_chunks("深海动物", chunks) == []
    assert rank_chunks(" ", chunks) == []
    assert rank_chunks("索引", []) == []
    assert rank_chunks("!!!", chunks) == []


def test_ties_are_deterministic_across_input_order():
    chunks = [chunk("z", "same evidence"), chunk("a", "same evidence")]
    assert [row["id"] for row in rank_chunks("evidence", chunks)] == ["a", "z"]
    assert rank_chunks("evidence", chunks) == rank_chunks("evidence", list(reversed(chunks)))


@pytest.mark.parametrize("limit", [0, -1, 101, 1.5, True])
def test_bad_limits(limit):
    with pytest.raises(ValueError, match="数量"):
        rank_chunks("q", [], limit=limit)


def test_missing_source_metadata_and_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="片段"):
        rank_chunks("q", [{"text": "q"}])
    with pytest.raises(ValueError, match="重复"):
        rank_chunks("q", [chunk("a", "q"), chunk("a", "different q")])


def test_safe_model_changes_ranking_without_changing_source(tmp_path):
    path = tmp_path / "model.json"
    weights = [0.0] * len(FEATURE_NAMES)
    weights[FEATURE_NAMES.index("title_coverage")] = 2.0
    LinearRanker(tuple(weights)).save(path)
    chunks = [chunk("a", "cache cache cache", "other"), chunk("z", "cache explanation", "cache")]
    result = rank_chunks("cache", chunks, ranker_path=str(path))
    assert result[0]["id"] == "z"
    assert result[0]["text"] == "cache explanation"
    assert result[0]["score"] == 2.0
    _, features = feature_rows("cache", chunks)
    assert load_ranker(path).score(features[1]) == result[0]["score"]


@pytest.mark.parametrize(
    "change",
    [
        {"weights": [float("nan")] * 6},
        {"weights": [True] * 6},
        {"features": ["wrong"]},
        {"version": 999},
        {"model_type": "pickle"},
        {"intercept": float("inf")},
        {"weights": "malformed"},
        {"metadata": []},
        {"weights": [10**400] * 6},
    ],
)
def test_model_rejects_unsafe_or_incompatible_values(tmp_path, change):
    payload = LinearRanker((0.0,) * 6).as_dict() | change
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        rank_chunks("cache", [chunk("a", "cache")], ranker_path=str(path))


def test_model_rejects_duplicate_keys_and_oversized_payload(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"version":1,"version":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_ranker(path)
    path.write_bytes(b" " * 1_048_577)
    with pytest.raises(ValueError, match="MiB"):
        load_ranker(path)


def joint_policy(embedding=None, rerank_limit=40):
    return {
        "candidate_limit": 100,
        "rrf_k": 60,
        "rerank_limit": rerank_limit,
        "embedding": embedding,
        "feature_version": "joint-v2-corpus-bm25",
    }


def test_joint_features_use_full_corpus_and_keep_semantic_only_candidates():
    chunks = [chunk("a", "cache evidence"), chunk("b", "working memory"), chunk("c", "unrelated distractor")]
    before = copy.deepcopy(chunks)
    pool = candidate_pool("cache", chunks, [0.2, 0.9, -0.5])
    assert {row["id"] for row in pool} == {"a", "b"}
    _, lexical_features = feature_rows("cache", chunks)
    by_id = {row["id"]: row for row in pool}
    assert by_id["a"]["_features"][:6] == lexical_features[0]
    assert by_id["b"]["bm25_rank"] is None
    assert by_id["b"]["_features"][6:] == pytest.approx([0.9, 1, 0, 1 / 61, 1 / 61, 0, 1])
    assert len(by_id["a"]["_features"]) == len(JOINT_FEATURE_NAMES)
    weights = [0.0] * 13
    weights[6] = 2
    model = LinearRanker(tuple(weights), metadata={"retrieval": joint_policy()}, version=2)
    ranked = rank_pool(pool, 2, "linear", model, 40)
    assert ranked[0]["id"] == "b"
    assert ranked[0]["score"] == 1.8
    assert "_features" not in ranked[0]
    assert chunks == before
    # A judged-only subset would give different IDF; it must not be substituted.
    assert feature_rows("cache", chunks[:1])[1][0][0] != by_id["a"]["_features"][0]


@pytest.mark.parametrize(
    "policy_change",
    [
        {"candidate_limit": True},
        {"rrf_k": 0},
        {"rerank_limit": 201},
        {"feature_version": "future"},
        {"embedding": {"model": "m"}},
        {"embedding": {"endpoint": "https://x.test/embeddings?key=secret", "model": "m"}},
    ],
)
def test_v2_model_rejects_incompatible_retrieval_policy(policy_change):
    with pytest.raises(ValueError):
        LinearRanker((0.0,) * 13, metadata={"retrieval": joint_policy() | policy_change}, version=2)


def test_v2_json_never_reinterprets_v1_features_and_keeps_fixed_candidate_budget(tmp_path):
    weights = [0.0] * 13
    weights[5] = 1  # Deliberately prefer longer text after recall.
    path = tmp_path / "joint.json"
    LinearRanker(tuple(weights), metadata={"retrieval": joint_policy(rerank_limit=30)}, version=2).save(path)
    chunks = [chunk(str(i), "cache " + "padding " * i) for i in range(30)]
    small = rank_chunks("cache", chunks, limit=1, ranker_path=str(path))
    larger = rank_chunks("cache", chunks, limit=8, ranker_path=str(path))
    assert small == larger[:1]
    assert small[0]["id"] == "29"
    assert small[0]["retrieval_method"] == "bm25_joint"
    payload = json.loads(path.read_text())
    payload["features"] = list(FEATURE_NAMES)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="特征"):
        load_ranker(path)


def test_semantic_v2_cannot_be_loaded_through_lexical_only_path(tmp_path):
    path = tmp_path / "semantic.json"
    policy = joint_policy({"endpoint": "https://x.test/v1/embeddings", "model": "m"})
    LinearRanker((0.0,) * 13, metadata={"retrieval": policy}, version=2).save(path)
    with pytest.raises(ValueError, match="需要匹配"):
        rank_chunks("cache", [chunk("a", "cache")], ranker_path=str(path))
