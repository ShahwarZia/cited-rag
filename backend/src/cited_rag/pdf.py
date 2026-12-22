"""PDF text extraction that preserves page numbers."""

import hashlib
from io import BytesIO
from pathlib import Path

import pdfplumber

from cited_rag.errors import PdfIngestionError
from cited_rag.models import PageText, ParsedDocument
from cited_rag.text import clean_text

DEFAULT_MAX_BYTES = 20_000_000
DEFAULT_MAX_PAGES = 200
# A gap wider than this share of the font size separates two words. LaTeX PDFs hold gaps instead of
# spaces, and pdfplumber's default of 3 points glued 18-39% of the letters in the three evaluation
# papers into runs of over 20. This ratio leaves no such run; x_tolerance=1.5 still glued three lines
# of small print, and 0.15 is only just below the narrowest word gap measured (0.152).
_X_TOLERANCE_RATIO = 0.1


def extract_pdf_bytes(
    data: bytes,
    *,
    filename: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> ParsedDocument:
    """Extract cleaned per-page text from raw PDF bytes."""
    if not filename:
        raise PdfIngestionError("Filename must not be empty")
    if not data:
        raise PdfIngestionError("PDF file is empty")
    if len(data) > max_bytes:
        raise PdfIngestionError(f"PDF file exceeds the {max_bytes} byte limit")
    content_hash = hashlib.sha256(data).hexdigest()

    # pdfplumber parses lazily, so page access and extraction can also fail on corrupt files.
    raw_pages: list[str] = []
    try:
        with pdfplumber.open(BytesIO(data)) as pdf:
            page_count = len(pdf.pages)
            if 1 <= page_count <= max_pages:
                raw_pages = [
                    page.extract_text(x_tolerance_ratio=_X_TOLERANCE_RATIO) or ""
                    for page in pdf.pages
                ]
    except Exception:  # noqa: BLE001 - pdfminer raises many unrelated types for bad input
        raise PdfIngestionError("Could not read PDF file") from None

    if page_count < 1:
        raise PdfIngestionError("PDF has no pages")
    if page_count > max_pages:
        raise PdfIngestionError(f"PDF exceeds the {max_pages} page limit")

    pages = tuple(
        PageText(page_number=number, text=text)
        for number, raw in enumerate(raw_pages, start=1)
        if (text := clean_text(raw)).strip()
    )
    if not pages:
        raise PdfIngestionError("PDF contains no extractable text")
    return ParsedDocument(
        filename=filename, content_hash=content_hash, page_count=page_count, pages=pages
    )


def extract_pdf(
    path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> ParsedDocument:
    """Extract cleaned per-page text from a PDF file."""
    if not path.is_file():
        raise PdfIngestionError(f"PDF file not found: {path.name}")
    try:
        if path.stat().st_size > max_bytes:
            raise PdfIngestionError(f"PDF file exceeds the {max_bytes} byte limit")
        data = path.read_bytes()
    except OSError:
        raise PdfIngestionError("Could not read PDF file") from None
    return extract_pdf_bytes(data, filename=path.name, max_bytes=max_bytes, max_pages=max_pages)
