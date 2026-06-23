"""Content hashing for idempotency and dedup.

File-level hash (SHA-256 of bytes) lets `ingest` skip unchanged files.
Chunk-level hash (SHA-256 of normalized text) backs the cross-document UNIQUE
constraint on chunks.content_hash, so identical text never embeds twice.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunk_hash(text: str) -> str:
    """Whitespace- and case-normalized hash, so trivial formatting differences
    collapse to the same chunk."""
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
