"""ragbot CLI entry point (Typer).

This module is the only place that wires Typer + Rich to the core packages.
Commands are added per implementation phase:

  Phase 1: config, --version          (this file)
  Phase 2: init-db
  Phase 3: ingest
  Phase 4: search, debug
  Phase 5: ask
  Phase 6: chat
  Phase 7: docs, reindex, stats, eval

`run()` is the installed entry point: it invokes the Typer app inside a single
boundary that maps RagbotError subclasses to clean messages + exit codes and
hides tracebacks unless RAGBOT_DEBUG is set.
"""

from __future__ import annotations

import os
import sys

import typer

from ragbot import __version__
from ragbot.commands import config_cmd, ingest, init_db
from ragbot.errors import RagbotError
from ragbot.ui.console import console, error

app = typer.Typer(
    name="ragbot",
    help="CLI-first RAG chatbot over PDFs (local Ollama + pgvector).",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"ragbot {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """ragbot — ask grounded questions about your PDFs from the terminal."""


# --- Phase 1 commands --------------------------------------------------------
app.command(name="config", help="Show the effective configuration.")(config_cmd.config)

# --- Phase 2 commands --------------------------------------------------------
app.command(name="init-db", help="Create or migrate the database schema.")(init_db.init_db)

# --- Phase 3 commands --------------------------------------------------------
app.command(name="ingest", help="Index a PDF or directory of PDFs.")(ingest.ingest)


def run() -> None:
    """Installed console-script entry point with the global error boundary."""
    debug = os.environ.get("RAGBOT_DEBUG", "").lower() in {"1", "true", "yes"}
    try:
        app()
    except RagbotError as exc:
        error(str(exc), hint=exc.hint)
        if debug:
            raise
        sys.exit(exc.exit_code)


if __name__ == "__main__":  # pragma: no cover
    run()
