"""Shared Rich console + small output helpers for the CLI."""

from __future__ import annotations

from rich.console import Console
from rich.theme import Theme

_theme = Theme(
    {
        "info": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "bold red",
        "hint": "dim",
        "you": "bold cyan",
        "bot": "bold green",
    }
)

# Singleton console used everywhere in the CLI.
console = Console(theme=_theme)
err_console = Console(theme=_theme, stderr=True)


def info(message: str) -> None:
    console.print(message, style="info")


def success(message: str) -> None:
    console.print(message, style="success")


def warning(message: str) -> None:
    console.print(f"Warning: {message}", style="warning")


def error(message: str, hint: str | None = None) -> None:
    err_console.print(f"Error: {message}", style="error")
    if hint:
        err_console.print(f"Hint: {hint}", style="hint")
