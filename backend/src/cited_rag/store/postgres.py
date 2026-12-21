"""Postgres/pgvector implementation of ChunkStore."""

from collections.abc import Iterable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from types import TracebackType
from typing import Any, Protocol, Self, cast
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from cited_rag.errors import StoreError
from cited_rag.models import ParsedDocument, SourceType, TextChunk
from cited_rag.store.base import SearchMode, SearchResult, StoredDocument
from cited_rag.store.queries import build_hybrid_query, build_keyword_query, build_vector_query
from cited_rag.store.schema import load_init_sql

_DOCUMENT_COLUMNS = "id, filename, content_hash, page_count, created_at"
_DOCUMENT_FIELDS = ("id", "filename", "content_hash", "page_count", "created_at")
_SEARCH_FIELDS = (
    "chunk_id",
    "document_id",
    "filename",
    "source_type",
    "chunk_index",
    "page_number",
    "char_start",
    "char_end",
    "text",
    "score",
)

_SELECT_BY_HASH = f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE content_hash = %(content_hash)s"
_INSERT_DOCUMENT = f"""
INSERT INTO documents (filename, content_hash, page_count)
VALUES (%(filename)s, %(content_hash)s, %(page_count)s)
RETURNING {_DOCUMENT_COLUMNS}
""".strip()
_INSERT_CHUNK = """
INSERT INTO chunks (
    document_id, source_type, chunk_index, page_number, char_start, char_end, text, embedding
)
VALUES (
    %(document_id)s, %(source_type)s, %(chunk_index)s, %(page_number)s,
    %(char_start)s, %(char_end)s, %(text)s, %(embedding)s::vector
)
""".strip()
_LIST_DOCUMENTS = f"SELECT {_DOCUMENT_COLUMNS} FROM documents ORDER BY created_at DESC, id"
_GET_DOCUMENT = f"SELECT {_DOCUMENT_COLUMNS} FROM documents WHERE id = %(id)s"
_DELETE_DOCUMENT = "DELETE FROM documents WHERE id = %(id)s"


class AsyncCursorProtocol(Protocol):
    """The slice of a psycopg async cursor this store uses."""

    @property
    def rowcount(self) -> int: ...

    async def execute(self, query: str, params: Any = None) -> Any: ...

    async def executemany(self, query: str, params_seq: Iterable[Any]) -> None: ...

    async def fetchone(self) -> Any: ...

    async def fetchall(self) -> Any: ...


class AsyncConnectionProtocol(Protocol):
    """The slice of a psycopg async connection this store uses."""

    def cursor(self) -> AbstractAsyncContextManager[AsyncCursorProtocol]: ...

    def transaction(self) -> AbstractAsyncContextManager[Any]: ...


class AsyncPoolProtocol(Protocol):
    """The slice of a psycopg async connection pool this store uses."""

    async def open(self) -> None: ...

    async def close(self) -> None: ...

    def connection(self) -> AbstractAsyncContextManager[AsyncConnectionProtocol]: ...


@contextmanager
def _database_errors() -> Iterator[None]:
    """Map driver and pool errors (all ``psycopg.Error``) to a credential-free StoreError."""
    try:
        yield
    except psycopg.Error as error:
        raise StoreError(f"Database operation failed: {type(error).__name__}") from None


async def _configure_connection(conn: psycopg.AsyncConnection[Any]) -> None:
    """Register pgvector types, tolerating a database where the extension is not yet installed.

    Searches pass embeddings as arrays cast with ``::vector``, so registration is optional. It
    must not stop a fresh database from handing out the connection ``ensure_schema`` needs.
    The type lookups open a transaction, so the connection is always rolled back to IDLE, which
    the pool requires after ``configure``.
    """
    try:
        await register_vector_async(conn)
    except psycopg.ProgrammingError:
        pass
    finally:
        await conn.rollback()


def _to_document(row: Sequence[Any]) -> StoredDocument:
    return StoredDocument.model_validate(dict(zip(_DOCUMENT_FIELDS, row, strict=True)))


class PostgresChunkStore:
    """ChunkStore backed by Postgres with the pgvector extension."""

    def __init__(self, pool: AsyncPoolProtocol, *, embedding_dimensions: int = 768) -> None:
        self._pool = pool
        self._dimensions = embedding_dimensions

    @classmethod
    def from_dsn(
        cls,
        dsn: str,
        *,
        embedding_dimensions: int = 768,
        min_size: int = 1,
        max_size: int = 5,
        timeout: float = 30.0,
    ) -> Self:
        """Build a store with its own connection pool. The pool opens on ``__aenter__``."""
        if not dsn.strip():
            raise StoreError("Database DSN must not be empty")
        if embedding_dimensions <= 0:
            raise StoreError("embedding_dimensions must be positive")
        if min_size <= 0 or max_size <= 0:
            raise StoreError("Pool sizes must be positive")
        if max_size < min_size:
            raise StoreError("max_size must not be smaller than min_size")
        if timeout <= 0:
            raise StoreError("timeout must be positive")
        pool = AsyncConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            open=False,
            configure=_configure_connection,
            kwargs={"prepare_threshold": None},
        )
        return cls(cast(AsyncPoolProtocol, pool), embedding_dimensions=embedding_dimensions)

    async def __aenter__(self) -> Self:
        with _database_errors():
            await self._pool.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the connection pool."""
        with _database_errors():
            await self._pool.close()

    async def ensure_schema(self) -> None:
        """Apply the idempotent schema. The DDL fixes the vector column at 768 dimensions."""
        with _database_errors():
            async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.execute(load_init_sql())

    async def save_document(
        self,
        doc: ParsedDocument,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> StoredDocument:
        """Save a document with its chunks, or return the existing one for the same hash."""
        if not chunks:
            raise StoreError("Cannot save a document without chunks")
        if len(chunks) != len(embeddings):
            raise StoreError("Number of chunks and embeddings must match")
        if any(len(embedding) != self._dimensions for embedding in embeddings):
            raise StoreError(f"Every embedding must have {self._dimensions} dimensions")
        with _database_errors():
            async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.execute(_SELECT_BY_HASH, {"content_hash": doc.content_hash})
                existing = await cur.fetchone()
                if existing is not None:
                    return _to_document(existing)
                await cur.execute(
                    _INSERT_DOCUMENT,
                    {
                        "filename": doc.filename,
                        "content_hash": doc.content_hash,
                        "page_count": doc.page_count,
                    },
                )
                row = await cur.fetchone()
                if row is None:
                    raise StoreError("Document insert returned no row")
                stored = _to_document(row)
                await cur.executemany(
                    _INSERT_CHUNK,
                    [
                        {
                            "document_id": stored.id,
                            "source_type": chunk.source_type,
                            "chunk_index": chunk.chunk_index,
                            "page_number": chunk.page_number,
                            "char_start": chunk.char_start,
                            "char_end": chunk.char_end,
                            "text": chunk.text,
                            "embedding": list(embedding),
                        }
                        for chunk, embedding in zip(chunks, embeddings, strict=True)
                    ],
                )
                return stored

    async def list_documents(self) -> list[StoredDocument]:
        """Return all documents, newest first."""
        with _database_errors():
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_LIST_DOCUMENTS)
                rows = await cur.fetchall()
        return [_to_document(row) for row in rows]

    async def get_document(self, document_id: UUID) -> StoredDocument | None:
        """Return one document, or None if it does not exist."""
        with _database_errors():
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(_GET_DOCUMENT, {"id": document_id})
                row = await cur.fetchone()
        return None if row is None else _to_document(row)

    async def delete_document(self, document_id: UUID) -> bool:
        """Delete a document (its chunks cascade). Return whether a row was deleted."""
        with _database_errors():
            async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                await cur.execute(_DELETE_DOCUMENT, {"id": document_id})
                return cur.rowcount > 0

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
        if top_k <= 0:
            raise StoreError("top_k must be positive")
        if rrf_k <= 0:
            raise StoreError("rrf_k must be positive")
        if mode != "vector" and not query_text.strip():
            raise StoreError("query_text must not be blank for keyword or hybrid search")
        if mode == "keyword":
            sql, params = build_keyword_query(
                query_text=query_text,
                top_k=top_k,
                document_ids=document_ids,
                source_types=source_types,
            )
        else:
            if query_embedding is None:
                raise StoreError("query_embedding is required for vector or hybrid search")
            if len(query_embedding) != self._dimensions:
                raise StoreError(f"query_embedding must have {self._dimensions} dimensions")
            if mode == "vector":
                sql, params = build_vector_query(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    document_ids=document_ids,
                    source_types=source_types,
                )
            else:
                sql, params = build_hybrid_query(
                    query_text=query_text,
                    query_embedding=query_embedding,
                    top_k=top_k,
                    rrf_k=rrf_k,
                    document_ids=document_ids,
                    source_types=source_types,
                )
        with _database_errors():
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(sql, params)
                rows = await cur.fetchall()
        return [
            SearchResult.model_validate(dict(zip(_SEARCH_FIELDS, row, strict=True))) for row in rows
        ]
