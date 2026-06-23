"""Ingestion orchestration: validate -> hash -> load -> clean -> chunk -> embed
-> upsert, with idempotency and audit logging.

Pure core: no Typer/Rich. The CLI command drives this and renders results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from ragbot.config import Settings
from ragbot.embedding.base import Embedder, embed_input
from ragbot.errors import ConfigurationError, UserError
from ragbot.ingestion.chunker import Chunker
from ragbot.ingestion.cleaning import clean_document
from ragbot.ingestion.dedupe import file_hash
from ragbot.ingestion.loaders.base import PdfLoader
from ragbot.ingestion.loaders.pymupdf_loader import PyMuPdfLoader
from ragbot.logging_setup import get_logger
from ragbot.vectorstore.base import ChunkRow, VectorStore

log = get_logger("ingestion")


@dataclass
class IngestResult:
    source_path: str
    status: str  # ok | skipped | empty
    document_id: str | None
    page_count: int
    chunks_created: int
    chunks_stored: int
    duration_ms: int
    reason: str | None = None


def build_loader(settings: Settings) -> PdfLoader:
    if settings.pdf_loader == "pymupdf":
        return PyMuPdfLoader()
    raise ConfigurationError(f"Unsupported pdf_loader: {settings.pdf_loader}")


def build_chunker(settings: Settings) -> Chunker:
    return Chunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        min_chunk_size=settings.min_chunk_size,
        encoding_name=settings.token_encoding,
    )


def assert_embedding_compatible(store: VectorStore, settings: Settings) -> None:
    """Refuse to mix vector spaces (design OD-10, strict)."""
    incompatible = store.embedding_signatures() - {settings.embedding_signature}
    if incompatible:
        raise ConfigurationError(
            f"Database was indexed with {sorted(incompatible)} but the active config "
            f"is {settings.embedding_signature}.",
            hint="Run `ragbot reindex`, or `ragbot init-db --recreate-schema` to switch models.",
        )


def ingest_file(
    path: str | Path,
    *,
    settings: Settings,
    store: VectorStore,
    embedder: Embedder,
    loader: PdfLoader | None = None,
    chunker: Chunker | None = None,
    force: bool = False,
) -> IngestResult:
    started = time.monotonic()
    p = Path(path)

    if not p.exists() or not p.is_file():
        raise UserError(f"File not found: {path}")
    if p.suffix.lower() != ".pdf":
        raise UserError(f"Not a PDF: {path}", hint="v1 ingests .pdf files only.")
    size_mb = p.stat().st_size / 1_000_000
    if size_mb > settings.pdf_max_size_mb:
        raise UserError(
            f"PDF is {size_mb:.0f}MB, over the {settings.pdf_max_size_mb}MB limit.",
            hint="Raise RAGBOT_PDF_MAX_SIZE_MB if this is expected.",
        )

    loader = loader or build_loader(settings)
    chunker = chunker or build_chunker(settings)

    fhash = file_hash(p)
    existing = store.get_document_by_hash(fhash)
    if existing and not force:
        return IngestResult(
            source_path=str(p),
            status="skipped",
            document_id=existing.id,
            page_count=existing.total_pages,
            chunks_created=0,
            chunks_stored=existing.chunk_count,
            duration_ms=int((time.monotonic() - started) * 1000),
            reason="unchanged (same file hash); use --force to re-index",
        )

    loaded = loader.load(str(p))
    cleaned = clean_document(loaded)
    chunks = chunker.chunk(cleaned)
    log.info(
        "document_loaded",
        source_path=str(p),
        page_count=loaded.page_count,
        chunk_count=len(chunks),
    )

    if not chunks:
        store.record_ingestion_run(
            document_id=None,
            source_path=str(p),
            status="empty",
            duration_ms=int((time.monotonic() - started) * 1000),
            error_message="no extractable text",
        )
        return IngestResult(
            source_path=str(p),
            status="empty",
            document_id=None,
            page_count=loaded.page_count,
            chunks_created=0,
            chunks_stored=0,
            duration_ms=int((time.monotonic() - started) * 1000),
            reason="no extractable text (scanned PDF without a text layer?)",
        )

    inputs = [embed_input(c.section_path, c.text) for c in chunks]
    vectors = embedder.embed_documents(inputs)

    title = (loaded.metadata.get("title") or "").strip() or p.stem
    document_id = store.create_document(
        source_path=str(p.resolve()),
        source_title=title,
        file_hash=fhash,
        total_pages=loaded.page_count,
        embedding_sig=embedder.signature,
        metadata={"author": loaded.metadata.get("author", "")},
    )

    rows = [
        ChunkRow(
            chunk_index=c.chunk_index,
            page_number=c.page_number,
            section_path=c.section_path,
            content=c.text,
            content_hash=c.content_hash,
            token_count=c.token_count,
            embedding=v,
            metadata={},
        )
        for c, v in zip(chunks, vectors, strict=True)
    ]
    stored = store.replace_chunks(document_id, rows)

    duration_ms = int((time.monotonic() - started) * 1000)
    tokens = sum(c.token_count for c in chunks)
    store.record_ingestion_run(
        document_id=document_id,
        source_path=str(p),
        status="ok",
        chunk_count=stored,
        tokens_consumed=tokens,
        duration_ms=duration_ms,
    )
    log.info(
        "document_ingested",
        document_id=document_id,
        chunks_created=len(chunks),
        chunks_stored=stored,
        duration_ms=duration_ms,
    )
    return IngestResult(
        source_path=str(p),
        status="ok",
        document_id=document_id,
        page_count=loaded.page_count,
        chunks_created=len(chunks),
        chunks_stored=stored,
        duration_ms=duration_ms,
    )
