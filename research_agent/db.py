"""Small transactional document store; all research records are project-scoped."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .lexical_index import backfill_lexical, index_chunk


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def uid() -> str:
    return uuid4().hex


class NotFoundError(ValueError):
    pass


def _install_corpus_revisions(conn: sqlite3.Connection) -> None:
    """Track changes to snapshot sources as part of the same SQLite write."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS corpus_revisions (
               project_id TEXT PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
               revision TEXT NOT NULL
           )"""
    )
    tables = {
        "records": ("id", "kind", "payload"),
        "pdf_assets": ("document_id", "sha256", "page_count"),
        "pdf_pages": ("document_id", "page_number", "text"),
    }
    for table, columns in tables.items():
        changed = " OR ".join(f"OLD.{column} IS NOT NEW.{column}" for column in (*columns, "project_id"))
        for event, row in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
            condition = f"{row}.kind IN ('document','chunk')" if table == "records" else "1"
            if event == "UPDATE":
                if table == "records":
                    condition = f"({condition} OR OLD.kind IN ('document','chunk'))"
                condition = f"({condition}) AND ({changed})"
            old_project = (
                "INSERT INTO corpus_revisions SELECT OLD.project_id, lower(hex(randomblob(16))) "
                "WHERE OLD.project_id IS NOT NEW.project_id "
                "ON CONFLICT(project_id) DO UPDATE SET revision=excluded.revision;"
                if event == "UPDATE"
                else ""
            )
            conn.execute(f"""CREATE TRIGGER IF NOT EXISTS corpus_{table}_{event.lower()}
                AFTER {event} ON {table} WHEN {condition}
                BEGIN
                    INSERT INTO corpus_revisions VALUES ({row}.project_id, lower(hex(randomblob(16))))
                    ON CONFLICT(project_id) DO UPDATE SET revision=excluded.revision;
                    {old_project}
                END""")


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        with self.connect() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
                    kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS records_scope ON records(project_id,kind,created_at);
                CREATE TABLE IF NOT EXISTS pdf_assets (
                    project_id TEXT NOT NULL, document_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL, pdf BLOB NOT NULL, page_count INTEGER NOT NULL,
                    PRIMARY KEY(project_id, document_id));
                CREATE TABLE IF NOT EXISTS pdf_pages (
                    project_id TEXT NOT NULL, document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY(project_id, document_id, page_number));
                CREATE TABLE IF NOT EXISTS visual_page_vectors (
                    project_id TEXT NOT NULL, document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL, model_id TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL, render_version TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL, vector_json TEXT NOT NULL,
                    PRIMARY KEY(project_id, document_id, page_number, model_id, render_version));
                CREATE TABLE IF NOT EXISTS visual_page_multivectors (
                    project_id TEXT NOT NULL, document_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL, model_id TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL, render_version TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL, token_count INTEGER NOT NULL, dimension INTEGER NOT NULL,
                    compressed_vectors BLOB NOT NULL,
                    PRIMARY KEY(project_id, document_id, page_number, model_id, render_version));
                CREATE TABLE IF NOT EXISTS text_embedding_models (
                    id INTEGER PRIMARY KEY,
                    endpoint TEXT NOT NULL, model TEXT NOT NULL,
                    dimension INTEGER NOT NULL CHECK(dimension > 0),
                    UNIQUE(endpoint, model));
                CREATE TABLE IF NOT EXISTS text_sentence_vectors (
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    model_id INTEGER NOT NULL REFERENCES text_embedding_models(id) ON DELETE CASCADE,
                    sentence_id TEXT NOT NULL,
                    parent_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
                    text_sha256 TEXT NOT NULL, embedding BLOB NOT NULL,
                    PRIMARY KEY(project_id, model_id, sentence_id));
                CREATE INDEX IF NOT EXISTS text_vectors_parent ON text_sentence_vectors(parent_id);
                CREATE INDEX IF NOT EXISTS text_vectors_document ON text_sentence_vectors(document_id);
                CREATE TABLE IF NOT EXISTS chunk_lexical_stats (
                    chunk_id TEXT PRIMARY KEY REFERENCES records(id) ON DELETE CASCADE,
                    version INTEGER NOT NULL, term_count INTEGER NOT NULL, unique_term_count INTEGER NOT NULL,
                    document_id TEXT NOT NULL DEFAULT '', text_sha256 TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS chunk_lexical_postings (
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    term TEXT NOT NULL,
                    chunk_id TEXT NOT NULL REFERENCES chunk_lexical_stats(chunk_id) ON DELETE CASCADE,
                    tf INTEGER NOT NULL, in_title INTEGER NOT NULL,
                    PRIMARY KEY(project_id, term, chunk_id));
                CREATE INDEX IF NOT EXISTS chunk_lexical_postings_chunk ON chunk_lexical_postings(chunk_id);
                CREATE TABLE IF NOT EXISTS text_chunk_vectors (
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    model_id INTEGER NOT NULL REFERENCES text_embedding_models(id) ON DELETE CASCADE,
                    chunk_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
                    text_sha256 TEXT NOT NULL, embedding BLOB NOT NULL,
                    PRIMARY KEY(project_id, model_id, chunk_id));
                CREATE INDEX IF NOT EXISTS text_chunk_vectors_chunk ON text_chunk_vectors(chunk_id);
                CREATE INDEX IF NOT EXISTS text_chunk_vectors_document ON text_chunk_vectors(document_id);
            """)
            conn.execute("BEGIN IMMEDIATE")
            backfill_lexical(conn)
            _install_corpus_revisions(conn)
            conn.execute("PRAGMA user_version=4")

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def projects(self) -> list[dict]:
        with self.connect() as conn:
            values = [json.loads(row[0]) for row in conn.execute("SELECT payload FROM projects")]
        return sorted(values, key=lambda item: item["updated_at"], reverse=True)

    def project(self, project_id: str) -> dict:
        with self.connect() as conn:
            row = conn.execute("SELECT payload FROM projects WHERE id=?", (project_id,)).fetchone()
        if not row:
            raise NotFoundError("课题不存在")
        return json.loads(row[0])

    def create_project(self, title: str, question: str, scope: str = "") -> dict:
        result = dict(
            id=uid(),
            title=title,
            question=question,
            scope=scope,
            archived=False,
            created_at=now(),
            updated_at=now(),
        )
        with self.lock, self.connect() as conn:
            conn.execute(
                "INSERT INTO projects VALUES (?,?)", (result["id"], json.dumps(result, ensure_ascii=False))
            )
        return result

    def update_project(self, project_id: str, fields: dict) -> dict:
        with self.lock:
            item = self.project(project_id)
            item.update(fields, updated_at=now())
            with self.connect() as conn:
                conn.execute(
                    "UPDATE projects SET payload=? WHERE id=?",
                    (json.dumps(item, ensure_ascii=False), project_id),
                )
            return item

    def delete_project(self, project_id: str) -> None:
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            # PDF 和视觉索引没有外键。文本向量、词面索引随 records 级联删除。
            for table in (
                "visual_page_multivectors",
                "visual_page_vectors",
                "pdf_pages",
                "pdf_assets",
                "records",
            ):
                conn.execute(f"DELETE FROM {table} WHERE project_id=?", (project_id,))
            if not conn.execute("DELETE FROM projects WHERE id=?", (project_id,)).rowcount:
                raise NotFoundError("课题不存在")

    def delete_conversation(self, project_id: str, conversation_id: str) -> None:
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conversation_id == "legacy":
                # 旧消息没有对话 ID。只清理它们引用的快照，保留独立检索。
                conn.execute(
                    """DELETE FROM records WHERE project_id=? AND kind='retrieval_snapshot'
                       AND json_extract(payload, '$.conversation_id') IS NULL
                       AND id IN (SELECT json_extract(payload, '$.snapshot_id') FROM records
                                  WHERE project_id=? AND kind='message'
                                  AND json_extract(payload, '$.conversation_id') IS NULL)""",
                    (project_id, project_id),
                )
                deleted = conn.execute(
                    """DELETE FROM records WHERE project_id=? AND kind='message'
                       AND json_extract(payload, '$.conversation_id') IS NULL""",
                    (project_id,),
                )
            else:
                deleted = conn.execute(
                    "DELETE FROM records WHERE project_id=? AND kind='conversation' AND id=?",
                    (project_id, conversation_id),
                )
                if deleted.rowcount:
                    conn.execute(
                        """DELETE FROM records WHERE project_id=? AND kind IN ('message','retrieval_snapshot')
                           AND json_extract(payload, '$.conversation_id')=?""",
                        (project_id, conversation_id),
                    )
            if not deleted.rowcount:
                raise NotFoundError("对话不存在或不属于当前课题")

    def list(self, project_id: str, kind: str) -> list[dict]:
        self.project(project_id)
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT payload FROM records WHERE project_id=? AND kind=? ORDER BY created_at,rowid",
                (project_id, kind),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def conversation_history(self, project_id: str, conversation_id: str | None) -> list[dict]:
        with self.connect() as conn:
            if conversation_id:
                self.get_in_transaction(conn, project_id, "conversation", conversation_id)
            rows = conn.execute(
                """SELECT json_extract(payload, '$.role'), json_extract(payload, '$.content')
                   FROM records WHERE project_id=? AND kind='message'
                   AND json_extract(payload, '$.conversation_id') IS ?
                   ORDER BY created_at DESC, rowid DESC LIMIT 8""",
                (project_id, conversation_id),
            ).fetchall()
        return [dict(role=role, content=content) for role, content in reversed(rows)]

    @staticmethod
    def touch_conversation(conn, project_id, conversation_id, question, snapshot_id=None):
        conversation = Store.get_in_transaction(conn, project_id, "conversation", conversation_id)
        if not conversation["title"]:
            conversation["title"] = " ".join(question.split())[:60] or "图片检索"
        conversation.update(updated_at=now(), pending_snapshot_id=snapshot_id)
        return Store.put_many_in_transaction(
            conn, project_id, [("conversation", conversation, conversation_id)]
        )[0]

    def save_chat(self, project_id, conversation_id, question, result):
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conversation_id:
                self.touch_conversation(conn, project_id, conversation_id, question)
            user = dict(role="user", content=question, citations=[], conversation_id=conversation_id)
            assistant = dict(role="assistant", content=result["answer"], conversation_id=conversation_id)
            for field in ("citations", "visual_references", "verification", "answer_trace"):
                if field in result:
                    assistant[field] = result[field]
            self.put_many_in_transaction(
                conn, project_id, [("message", user, None), ("message", assistant, None)]
            )

    def document_metadata(self, project_id: str) -> list[dict]:
        self.project(project_id)
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT id, json_extract(payload, '$.title'), json_extract(payload, '$.year')
                   FROM records WHERE project_id=? AND kind='document' ORDER BY created_at, rowid""",
                (project_id,),
            )
            return [{"id": doc_id, "title": title, "year": year} for doc_id, title, year in rows]

    def has_chunks(self, project_id: str) -> bool:
        with self.connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM records WHERE project_id=? AND kind='chunk' LIMIT 1", (project_id,)
                ).fetchone()
                is not None
            )

    def document_chunks(self, project_id: str, document_id: str) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT payload FROM records WHERE project_id=? AND kind='chunk'
                   AND json_extract(payload, '$.document_id')=? ORDER BY created_at,rowid""",
                (project_id, document_id),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def pdf_asset(self, project_id: str, document_id: str, *, include_data: bool = False):
        self.get(project_id, "document", document_id)
        columns = "sha256, page_count, pdf" if include_data else "sha256, page_count"
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT {columns} FROM pdf_assets WHERE project_id=? AND document_id=?",
                (project_id, document_id),
            ).fetchone()
        if row is None:
            return None
        result = {"sha256": row[0], "page_count": row[1]}
        if include_data:
            result["pdf"] = row[2]
        return result

    def get(self, project_id: str, kind: str, record_id: str) -> dict:
        with self.connect() as conn:
            return self.get_in_transaction(conn, project_id, kind, record_id)

    @staticmethod
    def get_in_transaction(conn, project_id: str, kind: str, record_id: str) -> dict:
        row = conn.execute(
            "SELECT payload FROM records WHERE id=? AND project_id=? AND kind=?",
            (record_id, project_id, kind),
        ).fetchone()
        if not row:
            raise NotFoundError("记录不存在或不属于当前课题")
        return json.loads(row[0])

    def put(self, project_id: str, kind: str, payload: dict, record_id: str | None = None) -> dict:
        return self.put_many(project_id, [(kind, payload, record_id)])[0]

    def put_many(self, project_id: str, items: list[tuple[str, dict, str | None]]) -> list[dict]:
        with self.lock, self.connect() as conn:
            return self.put_many_in_transaction(conn, project_id, items)

    @staticmethod
    def put_many_in_transaction(
        conn, project_id: str, items: list[tuple[str, dict, str | None]]
    ) -> list[dict]:
        """Write to a caller-owned transaction; the caller controls commit/rollback."""
        if not conn.execute("SELECT id FROM projects WHERE id=?", (project_id,)).fetchone():
            raise NotFoundError("课题不存在")
        result = []
        for kind, payload, record_id in items:
            item = dict(payload)
            item.update(id=record_id or payload.get("id") or uid(), project_id=project_id)
            item.setdefault("created_at", now())
            existing = conn.execute(
                "SELECT project_id,kind FROM records WHERE id=?", (item["id"],)
            ).fetchone()
            if existing and existing != (project_id, kind):
                raise ValueError("不能覆盖其他课题或其他类型的记录")
            conn.execute(
                "INSERT INTO records VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                (item["id"], project_id, kind, json.dumps(item, ensure_ascii=False), item["created_at"]),
            )
            if kind == "chunk":
                index_chunk(conn, project_id, item["id"], item)
            result.append(item)
        return result

    def update(self, project_id: str, kind: str, record_id: str, fields: dict) -> dict:
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            item = self.get_in_transaction(conn, project_id, kind, record_id)
            item.update(fields, updated_at=now())
            return self.put_many_in_transaction(conn, project_id, [(kind, item, record_id)])[0]

    def audit(self, project_id: str, action: str, entity_id: str, before: dict | None, after: dict | None):
        self.put(project_id, "audit", dict(action=action, entity_id=entity_id, before=before, after=after))

    def audited_update(self, project_id: str, kind: str, record_id: str, fields: dict, action: str):
        """Commit a mutation and its before/after audit in the same SQLite transaction."""
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            before = self.get_in_transaction(conn, project_id, kind, record_id)
            after = {**before, **fields, "updated_at": now()}
            return self.put_many_in_transaction(
                conn,
                project_id,
                [
                    (kind, after, record_id),
                    ("audit", dict(action=action, entity_id=record_id, before=before, after=after), None),
                ],
            )[0]
