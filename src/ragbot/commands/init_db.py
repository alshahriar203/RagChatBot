"""`ragbot init-db` — create or migrate the Postgres + pgvector schema."""

from __future__ import annotations

import typer

from ragbot.config import get_settings
from ragbot.errors import ConfigurationError
from ragbot.logging_setup import configure_logging, get_logger
from ragbot.ui.console import console, success, warning
from ragbot.vectorstore import schema
from ragbot.vectorstore.db import connect


def init_db(
    recreate_schema: bool = typer.Option(
        False,
        "--recreate-schema",
        help="Drop and recreate all ragbot tables. DESTROYS existing data.",
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt for --recreate-schema."
    ),
) -> None:
    """Create the schema on first run, or apply pending migrations."""
    settings = get_settings()
    configure_logging(settings)
    log = get_logger("init-db")

    if recreate_schema and not yes:
        confirmed = typer.confirm(
            "This will DROP all ragbot tables and delete every indexed document. Continue?"
        )
        if not confirmed:
            raise typer.Abort()

    conn = connect(settings.pg_dsn)
    try:
        if recreate_schema:
            warning("Dropping all ragbot tables ...")
            schema.recreate_schema(conn)
            log.info("schema_recreated")

        existing_dim = schema.installed_dimension(conn)
        if (
            existing_dim is not None
            and existing_dim != settings.embedding_dim
            and not recreate_schema
        ):
            raise ConfigurationError(
                f"Existing schema uses vector({existing_dim}) but "
                f"RAGBOT_EMBEDDING_DIM={settings.embedding_dim}.",
                hint="Re-run with --recreate-schema (drops data), then `ragbot reindex`.",
            )

        applied = schema.run_migrations(conn, settings.embedding_dim)
        final_dim = schema.installed_dimension(conn)
    finally:
        conn.close()

    if applied:
        success(f"Applied migrations: {', '.join(applied)}")
    else:
        console.print("Schema already up to date.", style="hint")

    console.print(
        f"Vector dimension: [info]{final_dim}[/info]   "
        f"Embedding signature: [info]{settings.embedding_signature}[/info]"
    )
    console.print(
        "Next: ingest a PDF with [info]ragbot ingest <path>[/info] "
        "(needs `ollama pull nomic-embed-text`).",
        style="hint",
    )
    log.info("init_db_completed", applied=applied, dimension=final_dim)
