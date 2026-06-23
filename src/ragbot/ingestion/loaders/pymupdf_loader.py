"""PyMuPDF-based PDF loader.

Extracts text block-by-block in reading order, joins hyphenated line breaks,
NFKC-normalizes, and classifies blocks as headings vs body using font size and
weight relative to the document's dominant (body) font. Cross-page header/footer
removal happens later in ``cleaning`` — this stage just produces clean structure.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from ragbot.errors import UserError
from ragbot.ingestion.loaders.base import Element, LoadedDocument

try:  # PyMuPDF >= 1.24 exposes both names; prefer the new one.
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

_BOLD_FLAG = 1 << 4  # span flag bit for bold in PyMuPDF
_SENTENCE_END = (".", "!", "?")


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        ln = ln.rstrip()
        if not out:
            out = ln
        elif out.endswith("-"):
            out = out[:-1] + ln.lstrip()  # de-hyphenate across the line break
        else:
            out = out + " " + ln.lstrip()
    return out


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C"
    )
    return re.sub(r"[ \t]+", " ", text).strip()


def _weighted_mode(weighted: list[tuple[float, int]]) -> float:
    counter: Counter[float] = Counter()
    for size, weight in weighted:
        counter[size] += weight
    return counter.most_common(1)[0][0] if counter else 0.0


def _looks_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    words = text.split()
    if not words or len(words) > 16:
        return False
    if not (size >= body_size + 1.0 or (bold and size >= body_size)):
        return False
    return not text.rstrip().endswith(_SENTENCE_END)


class PyMuPdfLoader:
    """Default loader. Implements the PdfLoader protocol."""

    def _open(self, path: str):
        try:
            return fitz.open(path)
        except Exception as exc:  # noqa: BLE001 - normalize to a user error
            raise UserError(
                f"Could not open PDF: {path}",
                hint="Is it a valid, non-encrypted PDF?",
            ) from exc

    def get_document_metadata(self, path: str) -> dict:
        doc = self._open(path)
        try:
            return dict(doc.metadata or {})
        finally:
            doc.close()

    def load(self, path: str) -> LoadedDocument:
        doc = self._open(path)
        # (page_number, y, text, dominant_size, bold)
        raw: list[tuple[int, float, str, float, bool]] = []
        try:
            page_count = doc.page_count
            for pno in range(page_count):
                page = doc[pno]
                for block in page.get_text("dict").get("blocks", []):
                    if block.get("type", 0) != 0:  # 0 == text block
                        continue
                    line_texts: list[str] = []
                    sizes: list[tuple[float, int]] = []
                    bold_chars = 0
                    total_chars = 0
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        line_texts.append("".join(s["text"] for s in spans))
                        for s in spans:
                            n = len(s["text"])
                            sizes.append((round(s["size"], 1), n))
                            total_chars += n
                            font = s.get("font", "")
                            if (s.get("flags", 0) & _BOLD_FLAG) or "bold" in font.lower():
                                bold_chars += n
                    text = _normalize(_join_lines(line_texts))
                    if not text:
                        continue
                    bold = total_chars > 0 and bold_chars / total_chars > 0.6
                    raw.append((pno + 1, block["bbox"][1], text, _weighted_mode(sizes), bold))
            meta = dict(doc.metadata or {})
        finally:
            doc.close()

        body_size = _weighted_mode([(size, len(text)) for _, _, text, size, _ in raw])
        heading_sizes = sorted(
            {size for _, _, t, size, bold in raw if _looks_heading(t, size, bold, body_size)},
            reverse=True,
        )
        level_of = {size: i + 1 for i, size in enumerate(heading_sizes)}

        elements: list[Element] = []
        for pno, _y, text, size, bold in raw:
            if _looks_heading(text, size, bold, body_size):
                elements.append(Element("heading", text, pno, level_of.get(size, 1)))
            else:
                elements.append(Element("body", text, pno, 0))

        return LoadedDocument(elements=elements, page_count=page_count, metadata=meta)
