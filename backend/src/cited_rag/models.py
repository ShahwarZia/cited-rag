"""Immutable domain models."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SourceType = Literal["pdf", "note", "branch_summary"]


class PageText(BaseModel):
    """Cleaned text of a single PDF page."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(ge=1)
    text: str


class ParsedDocument(BaseModel):
    """A parsed PDF: its identity and the text of pages that have any."""

    model_config = ConfigDict(frozen=True)

    filename: str = Field(min_length=1)
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    pages: tuple[PageText, ...]


class ChunkConfig(BaseModel):
    """Chunk size and overlap, in characters."""

    model_config = ConfigDict(frozen=True)

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class TextChunk(BaseModel):
    """A slice of source text with its exact offsets."""

    model_config = ConfigDict(frozen=True)

    source_type: SourceType
    chunk_index: int = Field(ge=0)
    page_number: int | None = Field(default=None, ge=1)
    char_start: int = Field(ge=0)
    char_end: int
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _end_after_start(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self
