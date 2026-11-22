"""Opt-in periodic updates, persisted in the project store; no catch-up bursts."""

import asyncio
from datetime import datetime, timedelta, timezone

from .workflow import new_run


def next_time(hours: int, base: datetime | None = None) -> str:
    return ((base or datetime.now(timezone.utc)) + timedelta(hours=hours)).isoformat()


async def tick(store, engine, settings, current: datetime | None = None):
    current = current or datetime.now(timezone.utc)
    for project in store.projects():
        if project["archived"]:
            continue
        for schedule in store.list(project["id"], "schedule"):
            if not schedule["enabled"] or datetime.fromisoformat(schedule["next_run_at"]) > current:
                continue
            pid = project["id"]
            with store.lock:
                # Advance before enqueueing: a crash cannot create a burst of repeated paid requests.
                store.update(
                    pid,
                    "schedule",
                    schedule["id"],
                    {"next_run_at": next_time(schedule["interval_hours"], current)},
                )
                pending = any(r["status"] in ("queued", "running", "paused") for r in store.list(pid, "run"))
                if pending or not settings.model_configured:
                    store.audit(
                        pid,
                        "schedule_skipped",
                        schedule["id"],
                        None,
                        {"reason": "课题有未结束任务或尚未配置模型"},
                    )
                    continue
                run = new_run(
                    store,
                    pid,
                    dict(
                        question=schedule["question"],
                        mode="update",
                        max_sources=8,
                        max_model_calls=schedule["max_model_calls"],
                        allow_web=schedule["allow_web"],
                    ),
                )
                store.update(pid, "schedule", schedule["id"], {"last_run_id": run["id"]})
                store.audit(pid, "schedule_triggered", schedule["id"], None, {"run_id": run["id"]})
                engine.launch(pid, run["id"])


async def scheduler_loop(store, engine, settings):
    while True:
        await tick(store, engine, settings)
        await asyncio.sleep(30)
