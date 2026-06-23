"""Builders that assemble core services from Settings.

Commands call these instead of constructing adapters directly, so swapping an
implementation (vector store, embedder, llm, reranker) is a one-line change here.
Grows as later phases add llm/reranker.
"""

from __future__ import annotations

from ragbot.config import Settings
from ragbot.embedding.base import Embedder
from ragbot.embedding.ollama_embedder import OllamaEmbedder
from ragbot.errors import ConfigurationError
from ragbot.vectorstore.pgvector_store import PgVectorStore


def build_vector_store(settings: Settings) -> PgVectorStore:
    return PgVectorStore(settings.pg_dsn)


def build_embedder(settings: Settings, *, batch_size: int = 64) -> Embedder:
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
            dimension=settings.embedding_dim,
            batch_size=batch_size,
        )
    raise ConfigurationError(
        f"Unsupported embedding_provider: {settings.embedding_provider}",
        hint="Set RAGBOT_EMBEDDING_PROVIDER=ollama.",
    )
