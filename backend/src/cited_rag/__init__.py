"""RAG backend that cites its sources."""

from cited_rag.chunking import chunk_document, chunk_page
from cited_rag.errors import CitedRagError, PdfIngestionError
from cited_rag.models import ChunkConfig, PageText, ParsedDocument, SourceType, TextChunk
from cited_rag.pdf import extract_pdf, extract_pdf_bytes

__version__ = "0.1.0"

__all__ = [
    "ChunkConfig",
    "CitedRagError",
    "PageText",
    "ParsedDocument",
    "PdfIngestionError",
    "SourceType",
    "TextChunk",
    "__version__",
    "chunk_document",
    "chunk_page",
    "extract_pdf",
    "extract_pdf_bytes",
]
