"""Transactional Chunk postings and BM25 corpus statistics in SQLite."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .retrieval import (
    BM25Query,
    LexicalTerms,
    channel_ranks,
    fuse_chunk_candidates,
    lexical_features,
    lexical_terms,
    normalize_text,
    rank_lexical_results,
    tokenize,
)

if TYPE_CHECKING:
    from .db import Store

_INDEX_VERSION = 1


def embedding_text(chunk: dict) -> str:
    return f"{chunk['title']}\n{chunk['text']}"


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_chunk(conn: sqlite3.Connection, project_id: str, chunk_id: str, chunk: dict) -> None:
    stats = lexical_terms(chunk)
    conn.execute(
        """INSERT INTO chunk_lexical_stats
           (chunk_id, version, term_count, unique_term_count, document_id, text_sha256)
           VALUES(?,?,?,?,?,?) ON CONFLICT(chunk_id) DO UPDATE SET
               version=excluded.version, term_count=excluded.term_count,
               unique_term_count=excluded.unique_term_count, document_id=excluded.document_id,
               text_sha256=excluded.text_sha256""",
        (
            chunk_id,
            _INDEX_VERSION,
            stats.length,
            stats.unique_count,
            chunk["document_id"],
            text_digest(embedding_text(chunk)),
        ),
    )
    conn.execute("DELETE FROM chunk_lexical_postings WHERE chunk_id=?", (chunk_id,))
    conn.executemany(
        """INSERT INTO chunk_lexical_postings(project_id, term, chunk_id, tf, in_title)
           VALUES(?,?,?,?,?)""",
        [(project_id, term, chunk_id, tf, term in stats.title_terms) for term, tf in stats.counts.items()],
    )


def backfill_lexical(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunk_lexical_stats)")}
    if "document_id" not in columns:
        conn.execute("ALTER TABLE chunk_lexical_stats ADD COLUMN document_id TEXT NOT NULL DEFAULT ''")
    if "text_sha256" not in columns:
        conn.execute("ALTER TABLE chunk_lexical_stats ADD COLUMN text_sha256 TEXT NOT NULL DEFAULT ''")
    missing = conn.execute(
        """SELECT r.project_id, r.id, r.payload, s.version
           FROM records AS r LEFT JOIN chunk_lexical_stats AS s ON s.chunk_id=r.id
           WHERE r.kind='chunk' AND (s.version IS NULL OR s.version<>? OR s.text_sha256='')""",
        (_INDEX_VERSION,),
    )
    for project_id, chunk_id, payload, version in missing:
        chunk = json.loads(payload)
        if version != _INDEX_VERSION:
            index_chunk(conn, project_id, chunk_id, chunk)
        else:
            conn.execute(
                "UPDATE chunk_lexical_stats SET document_id=?, text_sha256=? WHERE chunk_id=?",
                (chunk["document_id"], text_digest(embedding_text(chunk)), chunk_id),
            )


def _scope_revision(conn: sqlite3.Connection, project_id: str) -> str | None:
    row = conn.execute("SELECT revision FROM corpus_revisions WHERE project_id=?", (project_id,)).fetchone()
    return row[0] if row else None


@dataclass
class IndexedLexicalQuery:
    store: Store
    project_id: str
    query: str
    revision: str | None
    scope: dict[str, str]
    stats: dict[str, LexicalTerms]
    scores: dict[str, float]

    def __len__(self) -> int:
        return len(self.scope)

    def read_chunks(self, chunk_ids: Iterable[str]) -> list[dict]:
        ids = list(chunk_ids)
        if not ids:
            return []
        with self.store.connect() as conn:
            conn.execute("BEGIN")
            if _scope_revision(conn, self.project_id) != self.revision:
                raise ValueError("检索片段已变化，请重新检索。")
            rows = conn.execute(
                """SELECT r.id, r.payload, s.text_sha256
                   FROM json_each(?) AS requested CROSS JOIN records AS r
                   JOIN chunk_lexical_stats AS s ON s.chunk_id=r.id
                   WHERE r.id=requested.value AND r.project_id=? AND r.kind='chunk'""",
                (json.dumps(ids), self.project_id),
            )
            records = {
                chunk_id: payload for chunk_id, payload, digest in rows if digest == self.scope[chunk_id]
            }
        if len(records) != len(ids):
            raise ValueError("检索片段已变化，请重新检索。")
        return [json.loads(records[chunk_id]) for chunk_id in ids]

    def features(self, chunks: list[dict]) -> dict[str, list[float]]:
        terms = set(tokenize(self.query))
        normalized = normalize_text(self.query)
        return {
            c["id"]: lexical_features(
                terms, normalized, c["text"], self.stats[c["id"]], self.scores.get(c["id"], 0.0)
            )
            for c in chunks
        }

    def rank_bm25(self, limit: int, model=None) -> list[dict]:
        # The legacy linear model can move any positive BM25 hit into the top results.
        ranks = channel_ranks(self.scores, limit if model is None else None)
        chunks = self.read_chunks(ranks)
        rows = self.features(chunks) if model is not None else {}
        return rank_lexical_results(
            chunks,
            [self.scores[c["id"]] for c in chunks],
            [rows.get(c["id"], []) for c in chunks],
            limit,
            model,
        )

    def pool(self, lexical_ranks, semantic_scores, candidate_limit, rrf_k):
        semantic_ranks = (
            channel_ranks(semantic_scores, candidate_limit) if semantic_scores is not None else {}
        )
        chunks = self.read_chunks(lexical_ranks.keys() | semantic_ranks.keys())
        return fuse_chunk_candidates(
            chunks, self.scores, self.features(chunks), lexical_ranks, semantic_scores, semantic_ranks, rrf_k
        )


def read_lexical(
    store: Store, project_id: str, query: str, document_ids: set[str] | None = None
) -> IndexedLexicalQuery:
    store.project(project_id)
    terms = set(tokenize(query))
    scoped_ids = None if document_ids is None else json.dumps(sorted(document_ids))
    with store.connect() as conn:
        conn.execute("BEGIN")
        revision = _scope_revision(conn, project_id)
        records = conn.execute(
            """SELECT r.id, s.text_sha256, s.term_count, s.unique_term_count
               FROM records AS r JOIN chunk_lexical_stats AS s ON s.chunk_id=r.id
               WHERE r.project_id=? AND r.kind='chunk'
                 AND (? IS NULL OR s.document_id IN (SELECT value FROM json_each(?)))
               ORDER BY r.created_at, r.rowid""",
            (project_id, scoped_ids, scoped_ids),
        ).fetchall()
        scope = {chunk_id: digest for chunk_id, digest, _, _ in records}
        counts: dict[str, dict[str, int]] = {}
        titles: dict[str, set[str]] = {}
        frequency: Counter[str] = Counter()
        for term, chunk_id, tf, in_title in conn.execute(
            """SELECT p.term, p.chunk_id, p.tf, p.in_title
               FROM json_each(?) AS q CROSS JOIN chunk_lexical_postings AS p
               WHERE p.project_id=? AND p.term=q.value""",
            (json.dumps(sorted(terms)), project_id),
        ):
            if chunk_id in scope:
                counts.setdefault(chunk_id, {})[term] = tf
                frequency[term] += 1
                if in_title:
                    titles.setdefault(chunk_id, set()).add(term)
    stats = {
        chunk_id: LexicalTerms(counts.get(chunk_id, {}), titles.get(chunk_id, set()), length, unique)
        for chunk_id, _, length, unique in records
    }
    average = sum(row[2] for row in records) / len(records) if records else 0.0
    scorer = BM25Query(terms, len(records), average, frequency)
    scores = {chunk_id: scorer.score(stats[chunk_id]) for chunk_id in counts}
    return IndexedLexicalQuery(store, project_id, query, revision, scope, stats, scores)
