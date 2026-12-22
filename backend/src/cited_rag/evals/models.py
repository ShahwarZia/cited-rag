"""Models for the benchmark dataset, per-question results and report."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cited_rag.store.base import SearchMode

QueryType = Literal["lexical", "semantic", "unanswerable"]


class CorpusEntry(BaseModel):
    """A benchmark PDF, its attribution and where to download it."""

    model_config = ConfigDict(frozen=True)

    filename: str
    title: str
    authors: str
    venue: str
    license: str
    url: str
    sha256: str  # an empty string skips the check

    @field_validator("filename")
    @classmethod
    def _require_plain_filename(cls, value: str) -> str:
        # The name is joined to the download folder, so it must not lead out of it.
        if value in {"", ".", ".."} or "/" in value or "\\" in value:
            raise ValueError("filename must be a plain file name")
        return value


class EvalQuestion(BaseModel):
    """A question labeled with the pages that answer it, or as unanswerable."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    query_type: QueryType
    answerable: bool
    expected_filename: str | None = None
    # 1-based PDF page numbers. Each of these pages contains the full answer.
    expected_pages: list[int] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _require_consistent_labels(self) -> Self:
        if self.answerable == (self.query_type == "unanswerable"):
            raise ValueError("query_type must be 'unanswerable' exactly when answerable is false")
        if self.answerable:
            if not self.expected_filename:
                raise ValueError("an answerable question needs expected_filename")
            if not self.expected_pages or min(self.expected_pages) < 1:
                raise ValueError("an answerable question needs positive expected_pages")
        elif self.expected_filename is not None or self.expected_pages:
            raise ValueError("an unanswerable question must not name a file or pages")
        return self


class RetrievalCaseResult(BaseModel):
    """The score of one search. ``hit`` and ``reciprocal_rank`` are None when unanswerable."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    query_type: QueryType
    mode: SearchMode
    answerable: bool
    hit: bool | None
    reciprocal_rank: float | None
    latency_ms: float
    # Filename and page number of each result, best first.
    top_hits: list[tuple[str | None, int | None]]


class QaCaseResult(BaseModel):
    """The score of one answered question. ``page_hit`` is None when unanswerable."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    query_type: QueryType
    mode: SearchMode
    answerable: bool
    grounded: bool
    page_hit: bool | None
    cited_count: int
    verified_quote_count: int
    expected_page_citations: int
    dropped_citations: int
    latency_s: float
    failed: bool = False  # asking raised an error, so there was no answer to score


class RetrievalSummary(BaseModel):
    """Retrieval quality and latency of one search mode."""

    model_config = ConfigDict(frozen=True)

    mode: SearchMode
    answerable_count: int
    recall_at_k: float
    mrr_at_k: float
    lexical_recall_at_k: float | None
    semantic_recall_at_k: float | None
    median_latency_ms: float


class QaSummary(BaseModel):
    """Grounded Q&A quality and latency of one search mode."""

    model_config = ConfigDict(frozen=True)

    mode: SearchMode
    answerable_count: int
    unanswerable_count: int
    failed_count: int
    grounded_rate: float
    citation_page_accuracy: float
    citation_precision: float | None
    quote_verification_rate: float | None
    refusal_accuracy: float | None
    total_dropped_citations: int
    median_latency_s: float | None


class EvalReport(BaseModel):
    """A full benchmark run: its settings, summaries and per-question results."""

    model_config = ConfigDict(frozen=True)

    top_k: int
    rrf_k: int
    embed_model: str
    chat_model: str
    retrieval: list[RetrievalSummary]
    qa: list[QaSummary]
    retrieval_cases: list[RetrievalCaseResult]
    qa_cases: list[QaCaseResult]
