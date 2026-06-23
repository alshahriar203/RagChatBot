"""Central configuration for ragbot.

All settings load from environment variables (prefix ``RAGBOT_``) with a ``.env``
file for local development, via ``pydantic-settings``. Every value is type-checked
and has a local-first default (Ollama LLM + embeddings, native Postgres).

This module has no dependency on Typer or Rich — it is imported by both the CLI
and the (future) webapp, per the design's core/UI separation rule.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragbot.errors import ConfigurationError


class ConfigError(ConfigurationError):
    """Raised when configuration is invalid or internally inconsistent."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGBOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Database -------------------------------------------------------------
    pg_dsn: str = Field(
        default="postgresql://ragbot:ragbot@localhost:5432/ragbot",
        description="libpq connection string for Postgres + pgvector.",
    )

    # --- LLM (Ollama by default) ---------------------------------------------
    llm_provider: str = Field(default="ollama")
    llm_model: str = Field(default="llama3.1")
    llm_temperature: float = Field(default=0.1)
    ollama_base_url: str = Field(default="http://localhost:11434")

    # --- Embeddings (Ollama by default) --------------------------------------
    embedding_provider: str = Field(default="ollama")
    embedding_model: str = Field(default="nomic-embed-text")
    embedding_dim: int = Field(default=768)

    # --- Chunking -------------------------------------------------------------
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=64)
    min_chunk_size: int = Field(default=100)
    token_encoding: str = Field(
        default="cl100k_base",
        description="tiktoken encoding used to size chunks (approx for local models).",
    )

    # --- Retrieval ------------------------------------------------------------
    retrieval_top_k: int = Field(default=8)
    rerank_top_n: int = Field(default=4)
    min_similarity: float = Field(default=0.55)
    reranker: str = Field(default="none")  # none | cross_encoder | cohere
    use_mmr: bool = Field(default=False)

    # --- PDF ------------------------------------------------------------------
    pdf_loader: str = Field(default="pymupdf")
    pdf_max_size_mb: int = Field(default=100)

    # --- Session --------------------------------------------------------------
    max_history_turns: int = Field(default=10)
    session_ttl_days: int = Field(default=30)
    session_db_path: str = Field(default="~/.ragbot/sessions.db")

    # --- Input safety ---------------------------------------------------------
    max_input_length: int = Field(default=2000)

    # --- Observability --------------------------------------------------------
    log_level: str = Field(default="INFO")
    log_format: str = Field(default="json")  # json | text
    log_file: str | None = Field(default=None)  # None = stdout
    langsmith_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("RAGBOT_LANGSMITH_API_KEY", "LANGSMITH_API_KEY"),
    )

    # --- Optional cloud keys (pluggability hooks) -----------------------------
    openai_api_key: str | None = Field(default=None)
    anthropic_api_key: str | None = Field(default=None)
    cohere_api_key: str | None = Field(default=None)

    # --- Misc -----------------------------------------------------------------
    company_name: str = Field(default="Company")
    contact_info: str = Field(default="support@company.com")

    # ------------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------------
    @field_validator("log_format")
    @classmethod
    def _check_log_format(cls, v: str) -> str:
        if v not in {"json", "text"}:
            raise ValueError("log_format must be 'json' or 'text'")
        return v

    @field_validator("reranker")
    @classmethod
    def _check_reranker(cls, v: str) -> str:
        allowed = {"none", "cross_encoder", "cohere"}
        if v not in allowed:
            raise ValueError(f"reranker must be one of {sorted(allowed)}")
        return v

    # ------------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------------
    @property
    def embedding_signature(self) -> str:
        """Identifies the vector space. Stored on documents to prevent mixing."""
        return f"{self.embedding_provider}:{self.embedding_model}:{self.embedding_dim}"

    @property
    def session_db_file(self) -> Path:
        return Path(os.path.expanduser(self.session_db_path))

    @property
    def log_file_path(self) -> Path | None:
        return Path(os.path.expanduser(self.log_file)) if self.log_file else None

    def validate_runtime(self) -> None:
        """Fail fast on configuration that is structurally impossible.

        Provider reachability (Ollama up, Postgres up) is checked at call time,
        not here — this only catches static inconsistencies.
        """
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError("chunk_overlap must be smaller than chunk_size")
        if self.embedding_dim <= 0:
            raise ConfigError("embedding_dim must be positive")
        if not (0.0 <= self.min_similarity <= 1.0):
            raise ConfigError("min_similarity must be in [0, 1]")

        # Cloud providers, when selected, need their key. Ollama needs nothing here.
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ConfigError("llm_provider=openai requires RAGBOT_OPENAI_API_KEY")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ConfigError("llm_provider=anthropic requires RAGBOT_ANTHROPIC_API_KEY")
        if self.embedding_provider == "openai" and not self.openai_api_key:
            raise ConfigError("embedding_provider=openai requires RAGBOT_OPENAI_API_KEY")
        if self.reranker == "cohere" and not self.cohere_api_key:
            raise ConfigError("reranker=cohere requires RAGBOT_COHERE_API_KEY")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide singleton. Cached so the .env is parsed once."""
    settings = Settings()
    settings.validate_runtime()
    return settings
