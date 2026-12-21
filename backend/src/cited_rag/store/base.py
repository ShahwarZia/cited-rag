"""Store-neutral contract and result models for chunk storage and search."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from cited_rag.models import ParsedDocument, SourceType, TextChunk

SearchMode = Literal["hybrid", "vector", "keyword"]


class StoredDocument(BaseModel):
    """A persisted document."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    filename: str
    content_hash: str
    page_count: int
    created_at: datetime


class SearchResult(BaseModel):
    """A chunk returned by a search, with its relevance score."""

    model_config = ConfigDict(frozen=True)

    chunk_id: UUID
    document_id: UUID | None
    filename: str | None
    source_type: SourceType
    chunk_index: int
    page_number: int | None
    char_start: int
    char_end: int
    text: str
    score: float


class ChunkStore(Protocol):
    """Persistence and retrieval of embedded chunks."""

    async def ensure_schema(self) -> None:
        """Create the schema if it does not exist."""
        ...

    async def save_document(
        self,
        doc: ParsedDocument,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> StoredDocument:
        """Save a document and its chunks; return the existing one if the hash is known."""
        ...

    async def list_documents(self) -> list[StoredDocument]:
        """Return all documents, newest first."""
        ...

    async def get_document(self, document_id: UUID) -> StoredDocument | None:
        """Return one document, or None if it does not exist."""
        ...

    async def delete_document(self, document_id: UUID) -> bool:
        """Delete a document and its chunks; return whether it existed."""
        ...

    async def search(
        self,
        *,
        query_text: str,
        query_embedding: Sequence[float] | None = None,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
        document_ids: Sequence[UUID] | None = None,
        source_types: Sequence[SourceType] | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """Search chunks by vector similarity, keywords, or both fused with RRF."""
        ...
