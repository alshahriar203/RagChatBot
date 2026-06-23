"""Section-aware, token-aware recursive chunker.

Walks the loaded element stream, maintaining a heading stack so every body chunk
carries its section path (e.g. ["Pricing", "Plans"]) and the page it came from.
Body text is split with a recursive splitter sized in *tokens*; tiny trailing
chunks are merged into their neighbour within the same section.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragbot.ingestion.dedupe import chunk_hash
from ragbot.ingestion.loaders.base import LoadedDocument
from ragbot.ingestion.tokenizer import token_length_function

# Recurse from coarse (paragraph) to fine (word), never splitting mid-word
# unless forced.
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""]


@dataclass(frozen=True)
class Chunk:
    text: str
    chunk_index: int
    page_number: int
    section_path: list[str]
    content_hash: str
    token_count: int
    metadata: dict = field(default_factory=dict)


class Chunker:
    def __init__(
        self,
        *,
        chunk_size: int,
        chunk_overlap: int,
        min_chunk_size: int,
        encoding_name: str = "cl100k_base",
    ) -> None:
        self._len = token_length_function(encoding_name)
        self._min = min_chunk_size
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._len,
            separators=_SEPARATORS,
            keep_separator=True,
        )

    def chunk(self, loaded: LoadedDocument) -> list[Chunk]:
        stack: list[tuple[int, str]] = []  # (level, title)
        pieces: list[tuple[str, int, list[str]]] = []  # (text, page, section_path)

        for el in loaded.elements:
            if el.kind == "heading":
                while stack and stack[-1][0] >= el.level:
                    stack.pop()
                stack.append((el.level, el.text))
                continue
            section = [title for _, title in stack]
            for part in self._splitter.split_text(el.text):
                part = part.strip()
                if part:
                    pieces.append((part, el.page_number, section))

        merged = self._merge_small(pieces)
        return [
            Chunk(
                text=text,
                chunk_index=i,
                page_number=page,
                section_path=section,
                content_hash=chunk_hash(text),
                token_count=self._len(text),
            )
            for i, (text, page, section) in enumerate(merged)
        ]

    def _merge_small(
        self, pieces: list[tuple[str, int, list[str]]]
    ) -> list[tuple[str, int, list[str]]]:
        out: list[tuple[str, int, list[str]]] = []
        for text, page, section in pieces:
            if out and self._len(text) < self._min and out[-1][2] == section:
                prev_text, prev_page, prev_section = out[-1]
                out[-1] = (f"{prev_text} {text}", prev_page, prev_section)
            else:
                out.append((text, page, section))
        return out
