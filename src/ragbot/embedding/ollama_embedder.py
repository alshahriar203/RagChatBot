"""Ollama-backed embedder (default: nomic-embed-text, 768-dim).

Keeps the corpus fully local. Batches document embedding to amortize HTTP
round-trips, and translates Ollama/connection failures into the ragbot error
taxonomy with actionable hints (pull the model / start `ollama serve`).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import ollama

from ragbot.errors import ConfigurationError, SystemError
from ragbot.logging_setup import get_logger

log = get_logger("embedding")


def _chunked(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class OllamaEmbedder:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        dimension: int,
        batch_size: int = 64,
    ) -> None:
        self._model = model
        self._dim = dimension
        self._batch = batch_size
        self._base_url = base_url
        self._client = ollama.Client(host=base_url)
        self._dim_checked = False

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def signature(self) -> str:
        return f"ollama:{self._model}:{self._dim}"

    # ------------------------------------------------------------------
    def _call(self, inputs: list[str]) -> list[list[float]]:
        try:
            resp: Any = self._client.embed(model=self._model, input=inputs)
        except ollama.ResponseError as exc:
            if "not found" in str(exc).lower():
                raise ConfigurationError(
                    f"Ollama embedding model '{self._model}' is not available.",
                    hint=f"Pull it once: ollama pull {self._model}",
                ) from exc
            raise SystemError(f"Ollama embedding request failed: {exc}") from exc
        except (httpx.ConnectError, ConnectionError) as exc:
            raise SystemError(
                f"Cannot reach Ollama at {self._base_url}",
                hint="Is it running? Start it with `ollama serve`.",
            ) from exc

        vectors = getattr(resp, "embeddings", None)
        if vectors is None:
            vectors = resp["embeddings"]
        vectors = [list(map(float, v)) for v in vectors]
        self._check_dimension(vectors)
        return vectors

    def _check_dimension(self, vectors: list[list[float]]) -> None:
        if self._dim_checked or not vectors:
            return
        actual = len(vectors[0])
        if actual != self._dim:
            raise ConfigurationError(
                f"Model '{self._model}' returns {actual}-dim vectors but "
                f"RAGBOT_EMBEDDING_DIM={self._dim}.",
                hint=(
                    f"Set RAGBOT_EMBEDDING_DIM={actual}, then "
                    "`ragbot init-db --recreate-schema` and re-ingest."
                ),
            )
        self._dim_checked = True

    # ------------------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in _chunked(texts, self._batch):
            out.extend(self._call(batch))
            log.info("embedding_batch_completed", batch_size=len(batch), model=self._model)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._call([text])[0]
