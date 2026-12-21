from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cited_rag.errors import CitedRagError, StoreError
from cited_rag.store.base import SearchResult, StoredDocument
from cited_rag.store.schema import load_init_sql


def test_init_sql_is_idempotent_and_creates_extension() -> None:
    sql = load_init_sql()
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert "CREATE TABLE IF NOT EXISTS documents" in sql
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql


@pytest.mark.parametrize(
    "fragment",
    [
        "id UUID PRIMARY KEY DEFAULT gen_random_uuid()",
        "CHECK (length(filename) > 0)",
        "content_hash TEXT NOT NULL UNIQUE CHECK (content_hash ~ '^[0-9a-f]{64}$')",
        "CHECK (page_count >= 1)",
        "REFERENCES documents(id) ON DELETE CASCADE",
        "CHECK (chunk_index >= 0)",
        "CHECK (page_number IS NULL OR page_number >= 1)",
        "CHECK (char_start >= 0)",
        "CHECK (char_end > char_start)",
        "CHECK (length(text) > 0)",
        "embedding vector(768) NOT NULL",
        "fts tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED",
        "CONSTRAINT chunks_pdf_requires_document CHECK (source_type <> 'pdf' OR document_id IS NOT NULL)",
    ],
)
def test_init_sql_declares_columns_and_constraints(fragment: str) -> None:
    assert fragment in load_init_sql()


def test_init_sql_allows_future_source_types() -> None:
    assert "CHECK (source_type IN ('pdf', 'note', 'branch_summary'))" in load_init_sql()


@pytest.mark.parametrize(
    "fragment",
    [
        "ON chunks (document_id, chunk_index) WHERE document_id IS NOT NULL",
        "USING hnsw (embedding vector_cosine_ops)",
        "USING gin (fts)",
        "ON chunks (document_id);",
        "ON chunks (source_type);",
    ],
)
def test_init_sql_declares_indexes(fragment: str) -> None:
    sql = load_init_sql()
    assert fragment in sql
    assert "UNIQUE INDEX IF NOT EXISTS" in sql


def test_stored_document_is_frozen() -> None:
    doc = StoredDocument(
        id=uuid4(),
        filename="a.pdf",
        content_hash="0" * 64,
        page_count=1,
        created_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationError):
        doc.filename = "b.pdf"


def test_search_result_is_frozen() -> None:
    result = SearchResult(
        chunk_id=uuid4(),
        document_id=None,
        filename=None,
        source_type="note",
        chunk_index=0,
        page_number=None,
        char_start=0,
        char_end=5,
        text="hello",
        score=0.5,
    )
    assert result.document_id is None
    with pytest.raises(ValidationError):
        result.score = 1.0


def test_search_result_rejects_unknown_source_type() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            chunk_id=uuid4(),
            document_id=None,
            filename=None,
            source_type="video",  # type: ignore[arg-type]
            chunk_index=0,
            page_number=None,
            char_start=0,
            char_end=5,
            text="hello",
            score=0.5,
        )


def test_store_error_is_domain_error() -> None:
    assert issubclass(StoreError, CitedRagError)
    assert str(StoreError("boom")) == "boom"
