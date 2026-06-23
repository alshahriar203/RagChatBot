"""pgvector-backed VectorStore implementation.

Embeddings are written/queried as ``'[...]'::vector`` literals, so this works
without pgvector type registration or numpy. JSONB columns use psycopg's Jsonb
wrapper; ``section_path`` round-trips as a native ``text[]``.
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from ragbot.logging_setup import get_logger
from ragbot.vectorstore.base import ChunkRow, Document, RetrievedChunk
from ragbot.vectorstore.db import connect

log = get_logger("vectorstore")


def _vec_literal(embedding: list[float]) -> str:
    """Render a float list as a pgvector text literal: '[0.1,0.2,...]'."""
    return "[" + ",".join(map(str, embedding)) + "]"


def _to_document(row: dict[str, Any]) -> Document:
    return Document(
        id=str(row["id"]),
        source_path=row["source_path"],
        source_title=row["source_title"],
        file_hash=row["file_hash"],
        total_pages=row["total_pages"],
        chunk_count=row["chunk_count"],
        is_active=row["is_active"],
        embedding_sig=row["embedding_sig"],
        indexed_at=row["indexed_at"],
        metadata=row.get("metadata") or {},
    )


class PgVectorStore:
    """Concrete VectorStore over Postgres + pgvector."""

    def __init__(self, dsn: str) -> None:
        self._conn: psycopg.Connection = connect(dsn)

    # context-manager sugar -------------------------------------------------
    def __enter__(self) -> PgVectorStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if not self._conn.closed:
            self._conn.close()

    # --- document lifecycle ------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Document | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE file_hash = %s LIMIT 1", (file_hash,)
        ).fetchone()
        return _to_document(row) if row else None

    def get_document_by_path(self, source_path: str) -> Document | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE source_path = %s LIMIT 1", (source_path,)
        ).fetchone()
        return _to_document(row) if row else None

    def get_document(self, document_id: str) -> Document | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE id = %s", (document_id,)
        ).fetchone()
        return _to_document(row) if row else None

    def create_document(
        self,
        *,
        source_path: str,
        source_title: str,
        file_hash: str,
        total_pages: int,
        embedding_sig: str,
        metadata: dict | None = None,
    ) -> str:
        """Insert (or update on path conflict) a document; return its id."""
        row = self._conn.execute(
            """
            INSERT INTO documents
                (source_path, source_title, file_hash, total_pages, embedding_sig, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_path) DO UPDATE SET
                source_title  = EXCLUDED.source_title,
                file_hash     = EXCLUDED.file_hash,
                total_pages   = EXCLUDED.total_pages,
                embedding_sig = EXCLUDED.embedding_sig,
                indexed_at    = NOW(),
                metadata      = EXCLUDED.metadata
            RETURNING id
            """,
            (
                source_path,
                source_title,
                file_hash,
                total_pages,
                embedding_sig,
                Jsonb(metadata or {}),
            ),
        ).fetchone()
        self._conn.commit()
        return str(row["id"])

    def replace_chunks(self, document_id: str, chunks: list[ChunkRow]) -> int:
        """Replace all chunks for a document. Cross-document duplicates (same
        content_hash) are skipped. Returns the number of chunks now stored."""
        params = [
            (
                document_id,
                c.chunk_index,
                c.page_number,
                c.section_path,
                c.content,
                c.content_hash,
                c.token_count,
                _vec_literal(c.embedding),
                Jsonb(c.metadata),
            )
            for c in chunks
        ]
        with self._conn.transaction():
            self._conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            if params:
                with self._conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks
                            (document_id, chunk_index, page_number, section_path,
                             content, content_hash, token_count, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                        ON CONFLICT (content_hash) DO NOTHING
                        """,
                        params,
                    )
            stored = self._conn.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE document_id = %s", (document_id,)
            ).fetchone()["n"]
            self._conn.execute(
                "UPDATE documents SET chunk_count = %s WHERE id = %s", (stored, document_id)
            )
        return int(stored)

    def list_documents(self, active_only: bool = False) -> list[Document]:
        sql = "SELECT * FROM documents"
        if active_only:
            sql += " WHERE is_active = TRUE"
        sql += " ORDER BY indexed_at DESC"
        return [_to_document(r) for r in self._conn.execute(sql).fetchall()]

    def delete_document(self, document_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def set_document_active(self, document_id: str, active: bool) -> bool:
        cur = self._conn.execute(
            "UPDATE documents SET is_active = %s WHERE id = %s", (active, document_id)
        )
        self._conn.commit()
        return cur.rowcount > 0

    # --- retrieval ---------------------------------------------------------
    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float | None = None,
        ef_search: int = 40,
    ) -> list[RetrievedChunk]:
        vec = _vec_literal(query_embedding)
        with self._conn.transaction():
            # SET LOCAL takes a literal, not a bind param; ef_search is an int.
            self._conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            rows = self._conn.execute(
                """
                SELECT c.id, c.document_id, c.content, c.page_number, c.section_path,
                       d.source_title, d.source_path,
                       1 - (c.embedding <=> %s::vector) AS similarity
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.is_active = TRUE
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (vec, vec, top_k),
            ).fetchall()

        results = [
            RetrievedChunk(
                id=str(r["id"]),
                document_id=str(r["document_id"]),
                content=r["content"],
                page_number=r["page_number"],
                section_path=list(r["section_path"] or []),
                source_title=r["source_title"],
                source_path=r["source_path"],
                similarity=float(r["similarity"]),
                metadata={},
            )
            for r in rows
        ]
        if min_similarity is not None:
            results = [r for r in results if r.similarity >= min_similarity]
        return results

    # --- audit / observability --------------------------------------------
    def record_ingestion_run(
        self,
        *,
        document_id: str | None,
        source_path: str,
        status: str,
        chunk_count: int = 0,
        tokens_consumed: int = 0,
        duration_ms: int = 0,
        error_message: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO ingestion_runs
                (document_id, source_path, status, chunk_count, tokens_consumed,
                 duration_ms, error_message)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                document_id,
                source_path,
                status,
                chunk_count,
                tokens_consumed,
                duration_ms,
                error_message,
            ),
        )
        self._conn.commit()

    def log_unanswered(
        self,
        *,
        session_id: str | None,
        trace_id: str,
        query: str,
        fallback_reason: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO unanswered_queries (session_id, trace_id, query, fallback_reason)
            VALUES (%s, %s, %s, %s)
            """,
            (session_id, trace_id, query, fallback_reason),
        )
        self._conn.commit()

    # --- consistency / stats ----------------------------------------------
    def embedding_signatures(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT embedding_sig FROM documents"
        ).fetchall()
        return {r["embedding_sig"] for r in rows}

    def stats(self) -> dict:
        docs = self._conn.execute(
            """
            SELECT
                COUNT(*)                                    AS total,
                COUNT(*) FILTER (WHERE is_active)           AS active,
                COUNT(*) FILTER (WHERE NOT is_active)       AS inactive
            FROM documents
            """
        ).fetchone()
        chunk_total = self._conn.execute(
            "SELECT COUNT(*) AS n FROM chunks"
        ).fetchone()["n"]
        sigs = self.embedding_signatures()

        sizes: dict[str, int] = {}
        try:
            row = self._conn.execute(
                """
                SELECT
                    pg_total_relation_size('chunks')              AS chunks_bytes,
                    pg_relation_size('chunks_embedding_hnsw_idx') AS hnsw_bytes
                """
            ).fetchone()
            sizes = {"chunks_bytes": row["chunks_bytes"], "hnsw_bytes": row["hnsw_bytes"]}
        except psycopg.Error:
            self._conn.rollback()

        return {
            "documents_total": docs["total"],
            "documents_active": docs["active"],
            "documents_inactive": docs["inactive"],
            "chunks_total": chunk_total,
            "embedding_signatures": sorted(sigs),
            "sizes": sizes,
        }
