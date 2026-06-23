"""`ragbot config` — show the effective configuration (secrets redacted)."""

from __future__ import annotations

from rich.table import Table

from ragbot.config import get_settings
from ragbot.ui.console import console

# Field names whose values must never be printed in full.
_SECRET_FIELDS = {
    "openai_api_key",
    "anthropic_api_key",
    "cohere_api_key",
    "langsmith_api_key",
}


def _redact(name: str, value: object) -> str:
    if value is None:
        return "[hint](unset)[/hint]"
    if name in _SECRET_FIELDS:
        return "[success]set[/success] (redacted)"
    return str(value)


def config() -> None:
    """Print the effective ragbot configuration as resolved from env/.env."""
    settings = get_settings()

    table = Table(title="ragbot configuration", show_lines=False, header_style="bold")
    table.add_column("Setting", style="info", no_wrap=True)
    table.add_column("Value")

    for name in settings.model_fields:
        value = getattr(settings, name)
        table.add_row(name, _redact(name, value))

    table.add_row("[dim]embedding_signature[/dim]", settings.embedding_signature)

    console.print(table)
