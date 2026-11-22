from research_agent.db import Store


def test_same_timestamp_records_retain_insertion_order_across_updates(tmp_path):
    store = Store(tmp_path / "test.sqlite")
    project = store.create_project("project", "question")
    stamp = "2026-01-01T00:00:00+00:00"
    store.put_many(
        project["id"],
        [
            ("message", {"role": "user", "created_at": stamp}, "z-first"),
            ("message", {"role": "assistant", "created_at": stamp}, "a-second"),
        ],
    )
    store.update(project["id"], "message", "z-first", {"content": "updated"})
    assert [message["role"] for message in store.list(project["id"], "message")] == ["user", "assistant"]
