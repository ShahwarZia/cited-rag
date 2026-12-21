"""In-memory fakes for the store and model provider protocols."""

import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from cited_rag.models import ParsedDocument, SourceType, TextChunk
from cited_rag.providers.base import ChatMessage, ChatResponse
from cited_rag.rag.service import RagService
from cited_rag.store.base import SearchMode, SearchResult, StoredDocument


def make_result(
    text: str,
    *,
    filename: str | None = "a.pdf",
    page_number: int | None = 1,
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        source_type="pdf",
        chunk_index=chunk_index,
        page_number=page_number,
        char_start=0,
        char_end=len(text),
        text=text,
        score=1.0,
    )


def answer_json(grounded: bool, answer: str, citations: Sequence[tuple[str, str]] = ()) -> str:
    return json.dumps(
        {
            "grounded": grounded,
            "answer": answer,
            "citations": [{"source_id": sid, "quote": quote} for sid, quote in citations],
        }
    )


class FakeStore:
    def __init__(self, results: Sequence[SearchResult] = ()) -> None:
        self.results = list(results)
        self.documents: dict[UUID, StoredDocument] = {}
        self.saved: list[tuple[ParsedDocument, list[TextChunk], list[list[float]]]] = []
        self.searches: list[dict[str, Any]] = []
        self.schema_ensured = False

    async def ensure_schema(self) -> None:
        self.schema_ensured = True

    async def save_document(
        self,
        doc: ParsedDocument,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> StoredDocument:
        self.saved.append((doc, list(chunks), [list(e) for e in embeddings]))
        stored = StoredDocument(
            id=uuid4(),
            filename=doc.filename,
            content_hash=doc.content_hash,
            page_count=doc.page_count,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        self.documents[stored.id] = stored
        return stored

    async def list_documents(self) -> list[StoredDocument]:
        return list(self.documents.values())

    async def get_document(self, document_id: UUID) -> StoredDocument | None:
        return self.documents.get(document_id)

    async def delete_document(self, document_id: UUID) -> bool:
        return self.documents.pop(document_id, None) is not None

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
        self.searches.append(
            {
                "query_text": query_text,
                "query_embedding": query_embedding,
                "mode": mode,
                "top_k": top_k,
                "document_ids": document_ids,
                "source_types": source_types,
                "rrf_k": rrf_k,
            }
        )
        return self.results[:top_k]


class FakeFileStore:
    """Dict-backed FileStore; set ``error`` to make every operation raise it."""

    def __init__(self) -> None:
        self.files: dict[UUID, bytes] = {}
        self.error: Exception | None = None

    def _check(self) -> None:
        if self.error is not None:
            raise self.error

    async def save(self, document_id: UUID, data: bytes) -> None:
        self._check()
        self.files[document_id] = data

    async def load(self, document_id: UUID) -> bytes | None:
        self._check()
        return self.files.get(document_id)

    async def delete(self, document_id: UUID) -> bool:
        self._check()
        return self.files.pop(document_id, None) is not None


class FakeEmbedder:
    def __init__(self) -> None:
        self.documents: list[list[str]] = []
        self.queries: list[str] = []

    @property
    def dimensions(self) -> int:
        return 3

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.3, 0.2, 0.1]


class FakeChatModel:
    def __init__(self, content: str = "", *, model: str = "fake-model") -> None:
        self.content = content
        self.model = model
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "response_schema": response_schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return ChatResponse(content=self.content, model=self.model)


class Harness:
    """A RagService over fakes, plus a service factory that counts opens and closes."""

    def __init__(self) -> None:
        self.store = FakeStore()
        self.chat = FakeChatModel()
        self.files = FakeFileStore()
        self.service = RagService(self.store, FakeEmbedder(), self.chat, file_store=self.files)
        self.opened = 0
        self.closed = 0

    @asynccontextmanager
    async def factory(self) -> AsyncIterator[RagService]:
        self.opened += 1
        yield self.service
        self.closed += 1
