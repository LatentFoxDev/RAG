import asyncio
from datetime import datetime, timedelta, timezone

from research_agent.config import Settings
from research_agent.db import Store
from research_agent.scheduler import tick


class Engine:
    def __init__(self):
        self.launched = []

    def launch(self, pid, rid):
        self.launched.append((pid, rid))


def test_due_updates_are_opt_in_and_not_repeated(tmp_path):
    settings = Settings(_env_file=None, data_dir=tmp_path, model_name="test", model_allow_no_key=True)
    store = Store(tmp_path / "db.sqlite")
    project = store.create_project("课题", "更新问题")
    engine = Engine()
    current = datetime.now(timezone.utc)
    schedule = store.put(
        project["id"],
        "schedule",
        dict(
            enabled=False,
            interval_hours=24,
            question="检查新研究",
            allow_web=False,
            max_model_calls=8,
            next_run_at=(current - timedelta(days=5)).isoformat(),
        ),
    )
    asyncio.run(tick(store, engine, settings, current))
    assert not engine.launched
    store.update(project["id"], "schedule", schedule["id"], {"enabled": True})
    asyncio.run(tick(store, engine, settings, current))
    asyncio.run(tick(store, engine, settings, current))
    assert len(engine.launched) == 1
    assert len(store.list(project["id"], "run")) == 1
    assert store.list(project["id"], "run")[0]["mode"] == "update"
    asyncio.run(tick(store, engine, settings, current + timedelta(days=2)))
    assert len(engine.launched) == 1  # A queued task blocks another scheduled charge.
