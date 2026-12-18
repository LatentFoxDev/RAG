"""Server-owned, project-scoped retrieval snapshots and idempotent answer commits.

Only retrieval produces a snapshot; clients never submit passages or source paths.
SQLite transactions protect source revisions and answer leases across workers.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

from .db import NotFoundError, Store, now, uid

SNAPSHOT_TTL = timedelta(days=7)
# Two structured calls, each with at most two 300 s provider attempts, fit in
# the 25 minute request deadline. The lease cannot expire while that task runs.
ANSWER_TIMEOUT_SECONDS = 25 * 60
ANSWER_LEASE = timedelta(minutes=30)


class SnapshotConflict(ValueError):
    pass


class SnapshotBusy(SnapshotConflict):
    pass


_REVISION_PREFIX = "v2:"


def _revision(conn, project_id):
    row = conn.execute(
        """SELECT COALESCE(r.revision, 'initial')
           FROM projects AS p LEFT JOIN corpus_revisions AS r ON r.project_id=p.id
           WHERE p.id=?""",
        (project_id,),
    ).fetchone()
    if row is None:
        raise NotFoundError("课题不存在")
    return _REVISION_PREFIX + row[0]


def _legacy_revision(conn, project_id):
    digest = hashlib.sha256()
    queries = (
        "SELECT id,kind,payload FROM records WHERE project_id=? AND kind IN ('document','chunk') ORDER BY id",
        "SELECT document_id,sha256,page_count FROM pdf_assets WHERE project_id=? ORDER BY document_id",
        "SELECT document_id,page_number,text FROM pdf_pages WHERE project_id=? ORDER BY document_id,page_number",
    )
    for query in queries:
        for row in conn.execute(query, (project_id,)):
            digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def corpus_revision(store, project_id):
    with store.connect() as conn:
        conn.execute("BEGIN")
        return _revision(conn, project_id)


def _assert_revision(conn, project_id, expected):
    revision = _revision(conn, project_id)
    if not expected.startswith(_REVISION_PREFIX):
        # Snapshots issued before the migration retain their original validation until expiry.
        revision = _legacy_revision(conn, project_id)
    if revision != expected:
        raise SnapshotConflict("资料已发生变化，本批检索结果已失效，请重新检索后回答。")


def assert_revision(store, project_id, snapshot):
    with store.connect() as conn:
        conn.execute("BEGIN")
        _assert_revision(conn, project_id, snapshot["corpus_revision"])


def create_snapshot(store, project_id, question, results, trace, revision, *, conversation_id=None):
    with store.lock, store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        _assert_revision(conn, project_id, revision)
        snapshot = Store.put_many_in_transaction(
            conn,
            project_id,
            [
                (
                    "retrieval_snapshot",
                    {
                        "question": question,
                        "conversation_id": conversation_id,
                        "results": results,
                        "trace": trace,
                        "corpus_revision": revision,
                        "expires_at": (datetime.now(timezone.utc) + SNAPSHOT_TTL).isoformat(),
                        "lease": None,
                        "answer_result": None,
                    },
                    None,
                )
            ],
        )[0]
        if conversation_id:
            Store.touch_conversation(conn, project_id, conversation_id, question, snapshot["id"])
        return snapshot


def pending_retrieval(store, project_id, conversation_id):
    with store.connect() as conn:
        conn.execute("BEGIN")
        conversation = Store.get_in_transaction(conn, project_id, "conversation", conversation_id)
        sid = conversation.get("pending_snapshot_id")
        if not sid:
            return None
        snapshot = Store.get_in_transaction(conn, project_id, "retrieval_snapshot", sid)
        if snapshot.get("conversation_id") != conversation_id or snapshot.get("answer_result") is not None:
            return None
        if datetime.fromisoformat(snapshot["expires_at"]) <= datetime.now(timezone.utc):
            return {"question": snapshot["question"], "stale": True}
        try:
            _assert_revision(conn, project_id, snapshot["corpus_revision"])
        except SnapshotConflict:
            return {"question": snapshot["question"], "stale": True}
        return dict(
            question=snapshot["question"],
            snapshot_id=sid,
            results=snapshot["results"],
            trace=snapshot["trace"],
        )


def claim_answer(store, project_id, snapshot_id):
    """Return (snapshot, lease_id); a cached answer returns lease_id=None."""
    with store.lock, store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        snapshot = Store.get_in_transaction(conn, project_id, "retrieval_snapshot", snapshot_id)
        if datetime.fromisoformat(snapshot["expires_at"]) <= datetime.now(timezone.utc):
            raise SnapshotConflict("本批检索结果已过期，请重新检索后回答。")
        _assert_revision(conn, project_id, snapshot["corpus_revision"])
        if not snapshot["question"].strip():
            raise ValueError("请补充文字问题并重新检索，不能仅凭检索图片猜测需要回答的问题。")
        if not snapshot["results"]:
            raise ValueError("本次没有检索到证据，请调整问题或补充资料后重新检索。")
        if snapshot.get("answer_result") is not None:
            return snapshot, None
        lease = snapshot.get("lease")
        if lease and datetime.fromisoformat(lease["expires_at"]) > datetime.now(timezone.utc):
            raise SnapshotBusy("本批结果正在生成回答，请勿重复提交，稍后重试可读取已完成的回答。")
        lease_id = uid()
        snapshot["lease"] = {
            "id": lease_id,
            "expires_at": (datetime.now(timezone.utc) + ANSWER_LEASE).isoformat(),
        }
        Store.put_many_in_transaction(conn, project_id, [("retrieval_snapshot", snapshot, snapshot_id)])
        return snapshot, lease_id


def release_answer(store, project_id, snapshot_id, lease_id):
    with store.lock, store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            snapshot = Store.get_in_transaction(conn, project_id, "retrieval_snapshot", snapshot_id)
        except NotFoundError:
            return
        if (snapshot.get("lease") or {}).get("id") == lease_id:
            snapshot["lease"] = None
            Store.put_many_in_transaction(conn, project_id, [("retrieval_snapshot", snapshot, snapshot_id)])


def commit_answer(store, project_id, snapshot_id, lease_id, result):
    """Validate sources and atomically save messages + replayable response."""
    with store.lock, store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        snapshot = Store.get_in_transaction(conn, project_id, "retrieval_snapshot", snapshot_id)
        if (snapshot.get("lease") or {}).get("id") != lease_id:
            raise SnapshotConflict("本批回答的执行状态已变化，请刷新后重试。")
        _assert_revision(conn, project_id, snapshot["corpus_revision"])
        snapshot["lease"] = None
        snapshot["answer_result"] = result
        snapshot["answered_at"] = now()
        conversation_id = snapshot.get("conversation_id")
        if conversation_id:
            conversation = Store.get_in_transaction(conn, project_id, "conversation", conversation_id)
            if conversation.get("pending_snapshot_id") == snapshot_id:
                Store.touch_conversation(conn, project_id, conversation_id, snapshot["question"])
        Store.put_many_in_transaction(
            conn,
            project_id,
            [
                (
                    "message",
                    {
                        "role": "user",
                        "content": snapshot["question"],
                        "citations": [],
                        "snapshot_id": snapshot_id,
                        "conversation_id": conversation_id,
                    },
                    None,
                ),
                (
                    "message",
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "citations": result["citations"],
                        "visual_references": result["visual_references"],
                        "verification": result["verification"],
                        "answer_trace": result["answer_trace"],
                        "used_sources": result["used_sources"],
                        "snapshot_id": snapshot_id,
                        "conversation_id": conversation_id,
                    },
                    None,
                ),
                ("retrieval_snapshot", snapshot, snapshot_id),
            ],
        )
