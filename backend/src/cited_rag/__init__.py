"""RAG backend that cites its sources."""

from cited_rag.chunking import chunk_document, chunk_page
from cited_rag.errors import CitedRagError, PdfIngestionError, ProviderError
from cited_rag.models import ChunkConfig, PageText, ParsedDocument, SourceType, TextChunk
from cited_rag.pdf import extract_pdf, extract_pdf_bytes
from cited_rag.providers import (
    ChatMessage,
    ChatModel,
    ChatResponse,
    ChatRole,
    Embedder,
    OllamaChatModel,
    OllamaEmbedder,
)

__version__ = "0.1.0"

__all__ = [
    "ChatMessage",
    "ChatModel",
    "ChatResponse",
    "ChatRole",
    "ChunkConfig",
    "CitedRagError",
    "Embedder",
    "OllamaChatModel",
    "OllamaEmbedder",
    "PageText",
    "ParsedDocument",
    "PdfIngestionError",
    "ProviderError",
    "SourceType",
    "TextChunk",
    "__version__",
    "chunk_document",
    "chunk_page",
    "extract_pdf",
    "extract_pdf_bytes",
]
