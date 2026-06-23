"""Token counting for the chunker.

The chunker sizes chunks in tokens, not characters, so chunk sizes line up with
what the embedding model actually sees. We use tiktoken's cl100k_base as a stable
approximation for local (Ollama) models — exact for OpenAI-family tokenizers and
close enough for sizing decisions elsewhere. (Mismatched tokenizers between
chunker and embedder is a bug class we design out by funnelling through here.)
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import tiktoken


@lru_cache(maxsize=4)
def _encoder(encoding_name: str):
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:  # noqa: BLE001 - fall back to a known-good encoding
        return tiktoken.get_encoding("cl100k_base")


def token_length_function(encoding_name: str = "cl100k_base") -> Callable[[str], int]:
    enc = _encoder(encoding_name)

    def _len(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    return _len
