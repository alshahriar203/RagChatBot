"""Embedder interface.

``embed_documents`` and ``embed_query`` are kept separate because some models use
different instructions/prefixes for documents vs queries. ``signature`` identifies
the vector space ("provider:model:dim") and is stored on documents so the system
refuses to mix incompatible embeddings.
"""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...
    @property
    def dimension(self) -> int: ...
    @property
    def signature(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def embed_input(section_path: list[str], text: str) -> str:
    """Build the string actually embedded for a chunk: section context + body.
    Putting the heading path in the vector improves retrieval on questions whose
    wording matches the section rather than the body (design 9.7)."""
    if section_path:
        return " > ".join(section_path) + "\n" + text
    return text
