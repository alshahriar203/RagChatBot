"""Schema migration runner.

Migrations are numbered ``NNNN_name.sql`` files in ``migrations/``. A tiny
``schema_migrations`` table records which have run. No Alembic — overkill for a
CLI of this size (per the design). The embedding dimension is substituted into
the DDL at apply time because pgvector columns are dimension-specific.
"""

from __future__ import annotations

from pathlib import Path

import psycopg

from ragbot.errors import ConfigurationError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
DIM_PLACEHOLDER = "__EMBEDDING_DIM__"

# Tables this project owns, dropped (CASCADE) on --recreate-schema.
_OWNED_TABLES = (
    "chunks",
    "documents",
    "ingestion_runs",
    "unanswered_queries",
    "schema_migrations",
)


def _ensure_migrations_table(conn: psycopg.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version    TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )


def applied_versions(conn: psycopg.Connection) -> set[str]:
    _ensure_migrations_table(conn)
    rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    return {r["version"] for r in rows}


def discover_migrations() -> list[tuple[str, Path]]:
    files = sorted(MIGRATIONS_DIR.glob("[0-9]*.sql"))
    return [(f.stem, f) for f in files]


def _render(sql: str, embedding_dim: int) -> str:
    return sql.replace(DIM_PLACEHOLDER, str(int(embedding_dim)))


def recreate_schema(conn: psycopg.Connection) -> None:
    """Drop all owned tables so migrations can rebuild from scratch."""
    with conn.transaction():
        for table in _OWNED_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")


def run_migrations(conn: psycopg.Connection, embedding_dim: int) -> list[str]:
    """Apply pending migrations. Returns the versions applied this run."""
    done = applied_versions(conn)
    applied: list[str] = []
    for version, path in discover_migrations():
        if version in done:
            continue
        sql = _render(path.read_text(encoding="utf-8"), embedding_dim)
        try:
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (version,)
                )
        except psycopg.errors.UndefinedFile as exc:
            # CREATE EXTENSION vector failed: the OS package is missing.
            raise ConfigurationError(
                "The pgvector extension is not installed on this Postgres server.",
                hint="Install it once: sudo apt install postgresql-16-pgvector",
            ) from exc
        applied.append(version)
    return applied


def installed_dimension(conn: psycopg.Connection) -> int | None:
    """Introspect the dimension of chunks.embedding, if the table exists."""
    row = conn.execute(
        """
        SELECT a.atttypmod AS dim
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.relname = 'chunks' AND a.attname = 'embedding'
        """
    ).fetchone()
    if not row or row["dim"] is None or row["dim"] < 0:
        return None
    return int(row["dim"])
