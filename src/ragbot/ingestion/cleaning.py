"""Corpus-level text cleaning applied after loading.

Drops elements that pollute embeddings: page-number lines and running
headers/footers (text repeated across most pages). Intra-block normalization
(hyphen joins, NFKC, whitespace) already happened in the loader.
"""

from __future__ import annotations

import re
from collections import defaultdict

from ragbot.ingestion.loaders.base import LoadedDocument

_PAGE_NUMBER_PATTERNS = [
    re.compile(r"^\d{1,4}$"),
    re.compile(r"^page\s+\d+(\s+of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^\d+\s*/\s*\d+$"),
    re.compile(r"^[-–—]\s*\d+\s*[-–—]$"),
]


def _is_page_number(text: str) -> bool:
    t = text.strip()
    return any(p.match(t) for p in _PAGE_NUMBER_PATTERNS)


def _norm_key(text: str) -> str:
    return " ".join(text.split()).lower()


def clean_document(loaded: LoadedDocument, *, repeat_ratio: float = 0.8) -> LoadedDocument:
    page_count = loaded.page_count or 1

    pages_with_text: dict[str, set[int]] = defaultdict(set)
    for el in loaded.elements:
        pages_with_text[_norm_key(el.text)].add(el.page_number)

    # A running header/footer appears on (nearly) every page. A real section
    # heading rarely repeats on 3+ pages, so an absolute floor of 3 protects
    # headings on small documents while still catching true running elements.
    threshold = max(3, round(repeat_ratio * page_count))
    repeated = (
        {k for k, pages in pages_with_text.items() if len(pages) >= threshold}
        if page_count >= 3
        else set()
    )

    cleaned = [
        el
        for el in loaded.elements
        if not _is_page_number(el.text) and _norm_key(el.text) not in repeated
    ]
    return LoadedDocument(
        elements=cleaned, page_count=loaded.page_count, metadata=loaded.metadata
    )
