"""`ragbot ingest <path>` — index a PDF or a directory of PDFs."""

from __future__ import annotations

from pathlib import Path

import typer

from ragbot.config import get_settings
from ragbot.errors import UserError
from ragbot.factory import build_embedder, build_vector_store
from ragbot.ingestion.pipeline import (
    IngestResult,
    assert_embedding_compatible,
    ingest_file,
)
from ragbot.logging_setup import configure_logging
from ragbot.ui.console import console, error, success


def _print_result(res: IngestResult) -> None:
    if res.status == "ok":
        success(
            f"✓ {Path(res.source_path).name} — {res.page_count} pages, "
            f"{res.chunks_stored} chunks ({res.duration_ms} ms)"
        )
    elif res.status == "skipped":
        console.print(f"• {Path(res.source_path).name} — skipped: {res.reason}", style="hint")
    elif res.status == "empty":
        console.print(f"! {Path(res.source_path).name} — {res.reason}", style="warning")


def ingest(
    path: str = typer.Argument(..., help="A .pdf file or a directory of PDFs."),
    force: bool = typer.Option(False, "--force", help="Re-index even if the file is unchanged."),
    batch_size: int = typer.Option(64, "--batch-size", help="Embedding batch size."),
) -> None:
    """Load, chunk, embed, and store one or more PDFs."""
    settings = get_settings()
    configure_logging(settings)

    target = Path(path)
    if not target.exists():
        raise UserError(f"Path not found: {path}")
    pdfs = (
        sorted(p for p in target.glob("*.pdf"))
        if target.is_dir()
        else [target]
    )
    if not pdfs:
        raise UserError(f"No PDF files found in directory: {path}")

    store = build_vector_store(settings)
    embedder = build_embedder(settings, batch_size=batch_size)

    ok = skipped = empty = failed = 0
    try:
        assert_embedding_compatible(store, settings)
        for pdf in pdfs:
            try:
                with console.status(f"Ingesting {pdf.name} ..."):
                    res = ingest_file(
                        pdf, settings=settings, store=store, embedder=embedder, force=force
                    )
                _print_result(res)
                ok += res.status == "ok"
                skipped += res.status == "skipped"
                empty += res.status == "empty"
            except UserError as exc:
                # Bad single file: record, report, keep going (directory ingests).
                failed += 1
                store.record_ingestion_run(
                    document_id=None, source_path=str(pdf), status="error",
                    error_message=str(exc),
                )
                error(f"{pdf.name}: {exc}", hint=exc.hint)
    finally:
        store.close()

    if len(pdfs) > 1 or failed:
        console.print(
            f"\nIndexed {ok}/{len(pdfs)} files."
            + (f" Skipped {skipped}." if skipped else "")
            + (f" Empty {empty}." if empty else "")
            + (f" Failed {failed}." if failed else ""),
            style="info",
        )
    if failed:
        raise typer.Exit(code=1)
