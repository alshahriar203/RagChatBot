"""Error taxonomy with exit codes, per the design's error-UX section.

The CLI boundary (cli.py) maps these to single-line messages + exit codes and
hides tracebacks unless --debug is set. Core packages raise these instead of
leaking raw exceptions.
"""

from __future__ import annotations


class RagbotError(Exception):
    """Base for all expected, user-facing failures."""

    exit_code: int = 3
    hint: str | None = None

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        if hint is not None:
            self.hint = hint


class UserError(RagbotError):
    """Bad input the user can fix (missing file, malformed query)."""

    exit_code = 1


class ConfigurationError(RagbotError):
    """Missing/invalid configuration (e.g. unreachable model, bad DSN shape)."""

    exit_code = 2


class SystemError(RagbotError):
    """External dependency failed (Postgres down, Ollama unreachable, API 5xx)."""

    exit_code = 3
