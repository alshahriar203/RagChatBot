"""Loader interface and the structured output it produces.

A loader turns a source file into an ordered stream of ``Element``s — headings
and body paragraphs, each tagged with the page they came from. Keeping headings
as first-class elements (not flattened into text) is what lets the chunker build
section-aware chunks and preserve page citations.

Any future loader (DOCX, HTML, Markdown) implements ``PdfLoader.load`` and returns
the same ``LoadedDocument`` — the chunker/embedder/store never learn the source type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

ElementKind = Literal["heading", "body"]


@dataclass(frozen=True)
class Element:
    kind: ElementKind
    text: str
    page_number: int  # 1-indexed, matching the PDF
    level: int = 0  # heading level (1 = biggest); 0 for body


@dataclass(frozen=True)
class LoadedDocument:
    elements: list[Element]
    page_count: int
    metadata: dict = field(default_factory=dict)


class PdfLoader(Protocol):
    def load(self, path: str) -> LoadedDocument: ...
    def get_document_metadata(self, path: str) -> dict: ...
