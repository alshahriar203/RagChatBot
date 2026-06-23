"""Low-level Postgres connection helper.

A CLI command is short-lived, so we use a single connection per command rather
than a long-lived pool. Connection failures are translated into the ragbot error
taxonomy so the user sees a clean message instead of a psycopg traceback.

Embeddings are passed as ``'[...]'::vector`` string literals (see
``pgvector_store._vec_literal``), so no pgvector type registration is required.
"""

from __future__ import annotations

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from ragbot.errors import SystemError


def _endpoint(dsn: str) -> str:
    try:
        info = conninfo_to_dict(dsn)
        return f"{info.get('host', 'localhost')}:{info.get('port', '5432')}"
    except Exception:  # noqa: BLE001 - best-effort label only
        return "the configured host"


def connect(dsn: str) -> psycopg.Connection:
    """Open a connection with dict rows, or raise a clean SystemError."""
    try:
        return psycopg.connect(dsn, row_factory=dict_row)
    except psycopg.OperationalError as exc:
        raise SystemError(
            f"Cannot connect to Postgres at {_endpoint(dsn)}",
            hint="Is Postgres running, and is RAGBOT_PG_DSN correct?",
        ) from exc
