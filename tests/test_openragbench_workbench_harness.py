from research_agent.db import Store
from scripts.run_openragbench_workbench import clone_for_chat


def test_chat_clones_have_isolated_record_ids_and_empty_history(tmp_path):
    store = Store(tmp_path / "bench.sqlite")
    source = store.create_project("base", "test")
    doc = store.put(source["id"], "document", {"title": "paper", "content": "text", "kind": "pdf"})
    chunk = store.put(source["id"], "chunk", {"document_id": doc["id"], "text": "passage", "title": "paper"})
    first, first_map = clone_for_chat(store, source["id"], "same-question")
    second, second_map = clone_for_chat(store, source["id"], "same-question")
    assert first != second
    assert first_map[doc["id"]] != second_map[doc["id"]]
    assert store.list(first, "chunk")[0]["document_id"] == first_map[doc["id"]]
    assert store.list(second, "chunk")[0]["document_id"] == second_map[doc["id"]]
    assert store.list(first, "chunk")[0]["id"].endswith(chunk["id"])
    assert store.list(first, "message") == []
    assert store.list(second, "message") == []
