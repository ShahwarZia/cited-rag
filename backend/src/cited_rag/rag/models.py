"""Models for grounded question answering and ingestion results."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from cited_rag.models import SourceType
from cited_rag.store.base import SearchMode, StoredDocument


class RawCitation(BaseModel):
    """A citation as the model produced it, before verification."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    quote: str


class RawAnswer(BaseModel):
    """The model's structured answer, before verification."""

    model_config = ConfigDict(frozen=True)

    grounded: bool
    answer: str
    citations: list[RawCitation] = Field(default_factory=list)


class VerifiedCitation(BaseModel):
    """A citation whose metadata comes from the retrieved chunk, not from the model."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    chunk_id: UUID
    document_id: UUID | None
    filename: str | None
    source_type: SourceType
    page_number: int | None
    char_start: int
    char_end: int
    quote: str
    quote_verified: bool


class AskResponse(BaseModel):
    """A verified answer, or a refusal when the sources lack evidence."""

    model_config = ConfigDict(frozen=True)

    grounded: bool
    answer: str
    citations: list[VerifiedCitation]
    dropped_citations: int
    mode: SearchMode
    retrieved_count: int
    model: str | None = None


class IngestResult(BaseModel):
    """The stored document and how many chunks it produced."""

    model_config = ConfigDict(frozen=True)

    document: StoredDocument
    chunk_count: int
