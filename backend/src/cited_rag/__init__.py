"""RAG backend that cites its sources."""

from cited_rag.chunking import chunk_document, chunk_page
from cited_rag.errors import CitedRagError, PdfIngestionError, ProviderError, StoreError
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
from cited_rag.rag import (
    NOT_FOUND_ANSWER,
    AskResponse,
    IngestResult,
    RagService,
    RawAnswer,
    RawCitation,
    VerifiedCitation,
)
from cited_rag.store import (
    ChunkStore,
    FileStore,
    LocalFileStore,
    PostgresChunkStore,
    SearchMode,
    SearchResult,
    StoredDocument,
    load_init_sql,
)

__version__ = "0.1.0"

__all__ = [
    "NOT_FOUND_ANSWER",
    "AskResponse",
    "ChatMessage",
    "ChatModel",
    "ChatResponse",
    "ChatRole",
    "ChunkConfig",
    "ChunkStore",
    "CitedRagError",
    "Embedder",
    "FileStore",
    "IngestResult",
    "LocalFileStore",
    "OllamaChatModel",
    "OllamaEmbedder",
    "PageText",
    "ParsedDocument",
    "PdfIngestionError",
    "PostgresChunkStore",
    "ProviderError",
    "RagService",
    "RawAnswer",
    "RawCitation",
    "SearchMode",
    "SearchResult",
    "SourceType",
    "StoreError",
    "StoredDocument",
    "TextChunk",
    "VerifiedCitation",
    "__version__",
    "chunk_document",
    "chunk_page",
    "extract_pdf",
    "extract_pdf_bytes",
    "load_init_sql",
]
