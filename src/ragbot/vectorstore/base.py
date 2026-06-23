"""VectorStore interface and the row-level data models that cross the storage
boundary. Implementations (pgvector today, something else tomorrow) sit behind
this Protocol so the rest of the system never imports a DB driver directly.

No Typer/Rich here — pure core.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class ChunkRow:
    """A chunk ready to be written: text + its embedding + provenance."""

    chunk_index: int
    page_number: int
    section_path: list[str]
    content: str
    content_hash: str
    token_count: int
    embedding: list[float]
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned from a similarity search, with its score and source."""

    id: str
    document_id: str
    content: str
    page_number: int
    section_path: list[str]
    source_title: str
    source_path: str
    similarity: float
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Document:
    """A row of the documents table."""

    id: str
    source_path: str
    source_title: str
    file_hash: str
    total_pages: int
    chunk_count: int
    is_active: bool
    embedding_sig: str
    indexed_at: datetime
    metadata: dict = field(default_factory=dict)


class VectorStore(Protocol):
    # --- document lifecycle --------------------------------------------------
    def get_document_by_hash(self, file_hash: str) -> Document | None: ...
    def get_document_by_path(self, source_path: str) -> Document | None: ...
    def get_document(self, document_id: str) -> Document | None: ...
    def create_document(
        self,
        *,
        source_path: str,
        source_title: str,
        file_hash: str,
        total_pages: int,
        embedding_sig: str,
        metadata: dict | None = None,
    ) -> str: ...
    def replace_chunks(self, document_id: str, chunks: list[ChunkRow]) -> int: ...
    def list_documents(self, active_only: bool = False) -> list[Document]: ...
    def delete_document(self, document_id: str) -> bool: ...
    def set_document_active(self, document_id: str, active: bool) -> bool: ...

    # --- retrieval -----------------------------------------------------------
    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int,
        min_similarity: float | None = None,
        ef_search: int = 40,
    ) -> list[RetrievedChunk]: ...

    # --- observability / audit ----------------------------------------------
    def record_ingestion_run(
        self,
        *,
        document_id: str | None,
        source_path: str,
        status: str,
        chunk_count: int = 0,
        tokens_consumed: int = 0,
        duration_ms: int = 0,
        error_message: str | None = None,
    ) -> None: ...
    def log_unanswered(
        self,
        *,
        session_id: str | None,
        trace_id: str,
        query: str,
        fallback_reason: str,
    ) -> None: ...

    # --- consistency / stats -------------------------------------------------
    def embedding_signatures(self) -> set[str]: ...
    def stats(self) -> dict: ...
