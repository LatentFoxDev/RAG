import pytest

from research_agent.learning.distributed_study import (
    assert_replicas_synchronized,
    layout,
    partition,
    sum_values,
)


def test_four_workers_cover_every_item_once_even_with_remainder():
    source = list(range(11))
    shards = [partition(source, rank, 4) for rank in range(4)]
    assert sorted(item for shard in shards for item in shard) == source
    assert all(not (set(shards[i]) & set(shards[j])) for i in range(4) for j in range(i))
    assert [len(shard) for shard in shards] == [3, 3, 3, 2]


def test_empty_shards_and_invalid_rank():
    assert partition(["x"], 3, 4) == []
    with pytest.raises(ValueError):
        partition(["x"], 4, 4)


def test_single_process_does_not_need_torch(monkeypatch):
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    assert layout() == (0, 1, 0)
    assert sum_values([1.0, 2.0]) == [1.0, 2.0]
    assert assert_replicas_synchronized(object()) is None


def test_invalid_multinode_layout_is_rejected(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="单机"):
        layout()
