"""Transactional Chunk postings and BM25 corpus statistics in SQLite."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from copy import deepcopy
from typing import TYPE_CHECKING

from .retrieval import LexicalTerms, lexical_terms, score_lexical_terms, tokenize

if TYPE_CHECKING:
    from .db import Store

_INDEX_VERSION = 1


def index_chunk(conn: sqlite3.Connection, project_id: str, chunk_id: str, chunk: dict) -> None:
    stats = lexical_terms(chunk)
    conn.execute(
        """INSERT INTO chunk_lexical_stats(chunk_id, version, term_count, unique_term_count)
           VALUES(?,?,?,?) ON CONFLICT(chunk_id) DO UPDATE SET
               version=excluded.version, term_count=excluded.term_count,
               unique_term_count=excluded.unique_term_count""",
        (chunk_id, _INDEX_VERSION, stats.length, stats.unique_count),
    )
    conn.execute("DELETE FROM chunk_lexical_postings WHERE chunk_id=?", (chunk_id,))
    conn.executemany(
        """INSERT INTO chunk_lexical_postings(project_id, term, chunk_id, tf, in_title)
           VALUES(?,?,?,?,?)""",
        [(project_id, term, chunk_id, tf, term in stats.title_terms) for term, tf in stats.counts.items()],
    )


def backfill_lexical(conn: sqlite3.Connection) -> None:
    missing = conn.execute(
        """SELECT r.project_id, r.id, r.payload
           FROM records AS r LEFT JOIN chunk_lexical_stats AS s ON s.chunk_id=r.id
           WHERE r.kind='chunk' AND (s.version IS NULL OR s.version<>?)""",
        (_INDEX_VERSION,),
    )
    for project_id, chunk_id, payload in missing:
        index_chunk(conn, project_id, chunk_id, json.loads(payload))


class IndexedLexicalSnapshot:
    """Corpus lengths plus the postings for one query and one document scope."""

    def __init__(self, query: str, chunks: list[dict], stats: list[LexicalTerms], frequency: Counter[str]):
        self._query = query
        self._chunks = deepcopy(chunks)
        self._stats = stats
        self._frequency = frequency

    def assert_matches(self, chunks: list[dict]) -> None:
        if chunks != self._chunks:
            raise ValueError("检索范围或资料已变化，请重新读取倒排索引")

    def feature_rows(self, query: str, chunks: list[dict]) -> tuple[list[float], list[list[float]]]:
        self.assert_matches(chunks)
        if query != self._query:
            raise ValueError("检索问题已变化，请重新读取倒排索引")
        return score_lexical_terms(query, chunks, self._stats, self._frequency)


def read_lexical(
    store: Store, project_id: str, query: str, document_ids: set[str] | None = None
) -> tuple[list[dict], IndexedLexicalSnapshot]:
    store.project(project_id)
    terms = sorted(set(tokenize(query)))
    scoped_ids = None if document_ids is None else json.dumps(sorted(document_ids))
    with store.connect() as conn:
        conn.execute("BEGIN")
        records = conn.execute(
            """SELECT r.id, r.payload, s.term_count, s.unique_term_count
               FROM records AS r JOIN chunk_lexical_stats AS s ON s.chunk_id=r.id
               WHERE r.project_id=? AND r.kind='chunk'
                 AND (? IS NULL OR json_extract(r.payload, '$.document_id') IN (SELECT value FROM json_each(?)))
               ORDER BY r.created_at, r.rowid""",
            (project_id, scoped_ids, scoped_ids),
        ).fetchall()
        counts = {chunk_id: {} for chunk_id, *_ in records}
        titles = {chunk_id: set() for chunk_id in counts}
        frequency: Counter[str] = Counter()
        for term, chunk_id, tf, in_title in conn.execute(
            """SELECT p.term, p.chunk_id, p.tf, p.in_title
               FROM json_each(?) AS q CROSS JOIN chunk_lexical_postings AS p
               WHERE p.project_id=? AND p.term=q.value""",
            (json.dumps(terms), project_id),
        ):
            if chunk_id in counts:
                counts[chunk_id][term] = tf
                frequency[term] += 1
                if in_title:
                    titles[chunk_id].add(term)
    chunks = [json.loads(payload) for _, payload, _, _ in records]
    stats = [
        LexicalTerms(counts[chunk_id], titles[chunk_id], length, unique)
        for chunk_id, _, length, unique in records
    ]
    return chunks, IndexedLexicalSnapshot(query, chunks, stats, frequency)
