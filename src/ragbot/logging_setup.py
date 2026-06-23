"""Structured logging configuration.

Every component logs through structlog with a common envelope (timestamp, level,
event, plus bound context like trace_id / session_id / component). Output is JSON
by default (machine-parseable) or a friendly console renderer when
``RAGBOT_LOG_FORMAT=text``.

No Typer/Rich imports here — this is core infrastructure usable from the webapp too.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import structlog

from ragbot.config import Settings

_configured = False


def configure_logging(settings: Settings) -> None:
    """Idempotently configure stdlib logging + structlog from settings."""
    global _configured
    if _configured:
        return

    level = getattr(logging, settings.log_level.upper(), logging.INFO)

    # Route to file if requested, else stdout.
    stream: Any
    log_path: Path | None = settings.log_file_path
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = open(log_path, "a", encoding="utf-8")  # noqa: SIM115 (lives for process)
    else:
        stream = sys.stdout

    logging.basicConfig(format="%(message)s", stream=stream, level=level)

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if settings.log_format == "json":
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=stream is sys.stdout)

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=stream),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(component: str) -> structlog.stdlib.BoundLogger:
    """Return a logger bound to a component name (e.g. 'retriever', 'ingestion')."""
    return structlog.get_logger().bind(component=component)


def bind_trace(trace_id: str, session_id: str | None = None) -> None:
    """Bind trace/session ids into contextvars so all log lines carry them."""
    structlog.contextvars.bind_contextvars(trace_id=trace_id)
    if session_id is not None:
        structlog.contextvars.bind_contextvars(session_id=session_id)


def clear_trace() -> None:
    structlog.contextvars.clear_contextvars()
