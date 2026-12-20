"""Boundary-aware chunking with exact character offsets."""

import re
from typing import NamedTuple

from cited_rag.models import ChunkConfig, PageText, ParsedDocument, TextChunk


class _Boundary(NamedTuple):
    pattern: re.Pattern[str]
    keep: int  # characters of the match that belong to the chunk before it


# Highest priority first.
_BOUNDARIES = (
    _Boundary(re.compile(r"\n\n"), 0),
    _Boundary(re.compile(r"[.?!]\s"), 1),
    _Boundary(re.compile(r"\n"), 0),
    _Boundary(re.compile(r"[^\S\n]"), 0),  # any non-newline whitespace, e.g. space or tab
)


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _trim_end(text: str, end: int) -> int:
    while end > 0 and text[end - 1].isspace():
        end -= 1
    return end


def _boundary_end(text: str, start: int, floor: int, size: int, total_end: int) -> int | None:
    """Pick where the chunk starting at ``start`` ends, or None if no boundary fits.

    ``start`` is a non-whitespace offset. The result is a trimmed end greater than ``floor``
    and at most ``size`` characters after ``start``.
    """
    limit = start + size
    if total_end <= limit:
        return total_end
    lowest = max(floor, start)
    for boundary in _BOUNDARIES:
        best: int | None = None
        for match in boundary.pattern.finditer(text, start, limit + 2):
            end = match.start() + boundary.keep
            if end > limit:
                continue
            end = _trim_end(text, end)
            if end > lowest:
                best = end
        if best is not None:
            return best
    return None


def _overlap_start(text: str, start: int, end: int, overlap: int) -> int:
    """Where the next chunk begins: up to ``overlap`` characters back, at a word start if any.

    Without a word start in range, step back mid-token only if the chunk itself ended mid-token;
    otherwise start at ``end`` so a whole word is never cut in half.
    """
    if overlap == 0:
        return end
    low = max(end - overlap, start + 1)
    for index in range(low, end):
        if not text[index].isspace() and text[index - 1].isspace():
            return index
    if end < len(text) and not text[end].isspace():
        return low
    return end


def chunk_page(page: PageText, config: ChunkConfig, *, start_index: int = 0) -> list[TextChunk]:
    """Split one page into chunks whose offsets index into ``page.text``."""
    text = page.text
    total_end = _trim_end(text, len(text))
    start = _skip_whitespace(text, 0)
    chunks: list[TextChunk] = []
    previous_end = 0
    while previous_end < total_end:
        end = _boundary_end(text, start, previous_end, config.chunk_size, total_end)
        fresh = _skip_whitespace(text, previous_end)
        if end is None and start < fresh:
            # The overlap left no room for new text: drop it if that yields a boundary.
            end = _boundary_end(text, fresh, previous_end, config.chunk_size, total_end)
            if end is not None:
                start = fresh
        if end is None:
            # A single token longer than chunk_size: hard cut, keeping the overlap.
            end = _trim_end(text, start + config.chunk_size)
            if end <= previous_end:
                start = fresh
                end = start + config.chunk_size
        chunks.append(
            TextChunk(
                source_type="pdf",
                chunk_index=start_index + len(chunks),
                page_number=page.page_number,
                char_start=start,
                char_end=end,
                text=text[start:end],
            )
        )
        previous_end = end
        start = _skip_whitespace(text, _overlap_start(text, start, end, config.chunk_overlap))
    return chunks


def chunk_document(doc: ParsedDocument, config: ChunkConfig | None = None) -> list[TextChunk]:
    """Chunk every page of a document, numbering chunks sequentially."""
    config = config or ChunkConfig()
    chunks: list[TextChunk] = []
    for page in doc.pages:
        chunks.extend(chunk_page(page, config, start_index=len(chunks)))
    return chunks
