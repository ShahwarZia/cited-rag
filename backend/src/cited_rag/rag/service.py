"""Framework-free RAG service: ingestion and citation-grounded question answering."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from cited_rag.chunking import chunk_document
from cited_rag.models import ChunkConfig, ParsedDocument, SourceType
from cited_rag.pdf import extract_pdf, extract_pdf_bytes
from cited_rag.providers.base import ChatModel, Embedder
from cited_rag.rag.models import AskResponse, IngestResult, RawAnswer
from cited_rag.rag.prompts import (
    DEFAULT_MAX_CONTEXT_CHARS,
    NOT_FOUND_ANSWER,
    build_qa_messages,
    format_context,
)
from cited_rag.rag.verify import parse_raw_answer, verify_answer
from cited_rag.store.base import ChunkStore, SearchMode, SearchResult, StoredDocument
from cited_rag.store.files import FileStore


class RagService:
    """Ingests PDFs and answers questions with verified citations."""

    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        chat_model: ChatModel,
        *,
        chunk_config: ChunkConfig | None = None,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        file_store: FileStore | None = None,
    ) -> None:
        if max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive")
        self._store = store
        self._file_store = file_store
        self._embedder = embedder
        self._chat_model = chat_model
        self._chunk_config = chunk_config
        self._max_context_chars = max_context_chars

    async def ingest_bytes(self, data: bytes, *, filename: str) -> IngestResult:
        """Ingest a PDF from raw bytes."""
        result = await self._ingest(extract_pdf_bytes(data, filename=filename))
        await self._save_file(result.document.id, data)
        return result

    async def ingest_file(self, path: Path) -> IngestResult:
        """Ingest a PDF from a file on disk."""
        result = await self._ingest(extract_pdf(path))
        if self._file_store is not None:
            await self._save_file(result.document.id, await asyncio.to_thread(path.read_bytes))
        return result

    async def _ingest(self, doc: ParsedDocument) -> IngestResult:
        chunks = chunk_document(doc, self._chunk_config)
        embeddings = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        stored = await self._store.save_document(doc, chunks, embeddings)
        return IngestResult(document=stored, chunk_count=len(chunks))

    async def _save_file(self, document_id: UUID, data: bytes) -> None:
        if self._file_store is not None:
            await self._file_store.save(document_id, data)

    async def list_documents(self) -> list[StoredDocument]:
        """Return all documents, newest first."""
        return await self._store.list_documents()

    async def delete_document(self, document_id: UUID) -> bool:
        """Delete a document and its stored file; return whether the document existed."""
        deleted = await self._store.delete_document(document_id)
        if deleted and self._file_store is not None:
            await self._file_store.delete(document_id)
        return deleted

    async def get_document_file(self, document_id: UUID) -> tuple[StoredDocument, bytes] | None:
        """Return a document and its original PDF bytes, or None if either is missing."""
        document = await self._store.get_document(document_id)
        if document is None or self._file_store is None:
            return None
        data = await self._file_store.load(document_id)
        if data is None:
            return None
        return document, data

    async def retrieve(
        self,
        question: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
        document_ids: Sequence[UUID] | None = None,
        source_types: Sequence[SourceType] | None = None,
        rrf_k: int = 60,
    ) -> list[SearchResult]:
        """Return the chunks that best match a question, best first."""
        if not question.strip():
            raise ValueError("question must not be blank")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        query_embedding = None if mode == "keyword" else await self._embedder.embed_query(question)
        return await self._store.search(
            query_text=question,
            query_embedding=query_embedding,
            mode=mode,
            top_k=top_k,
            document_ids=document_ids,
            source_types=source_types,
            rrf_k=rrf_k,
        )

    async def ask(
        self,
        question: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
        document_ids: Sequence[UUID] | None = None,
        source_types: Sequence[SourceType] | None = None,
        rrf_k: int = 60,
    ) -> AskResponse:
        """Answer a question from retrieved chunks, or refuse when they lack evidence."""
        results = await self.retrieve(
            question,
            mode=mode,
            top_k=top_k,
            document_ids=document_ids,
            source_types=source_types,
            rrf_k=rrf_k,
        )
        if not results:
            return AskResponse(
                grounded=False,
                answer=NOT_FOUND_ANSWER,
                citations=[],
                dropped_citations=0,
                mode=mode,
                retrieved_count=0,
                model=None,
            )

        context, source_map = format_context(results, max_chars=self._max_context_chars)
        response = await self._chat_model.generate(
            build_qa_messages(question, context),
            response_schema=RawAnswer.model_json_schema(),
            temperature=0.0,
        )
        return verify_answer(
            parse_raw_answer(response.content),
            source_map,
            mode=mode,
            retrieved_count=len(results),
            model=response.model,
        )
