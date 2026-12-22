from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, ClassVar
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg_pool import PoolTimeout

import cited_rag
from cited_rag.errors import StoreError
from cited_rag.models import PageText, ParsedDocument, TextChunk
from cited_rag.store import postgres
from cited_rag.store.base import ChunkStore, StoredDocument
from cited_rag.store.postgres import PostgresChunkStore
from cited_rag.store.schema import load_init_sql

pytestmark = pytest.mark.anyio

DIMS = 3
HASH = "a" * 64
SECRET_DSN = "postgresql://admin:hunter2@db.internal.example:5432/prod"
CREATED = datetime(2026, 1, 1, tzinfo=UTC)


class FakeCursor:
    def __init__(self, state: FakeState) -> None:
        self._state = state

    @property
    def rowcount(self) -> int:
        return self._state.rowcount

    async def execute(self, query: str, params: Any = None) -> Any:
        if self._state.error is not None:
            raise self._state.error
        self._state.executed.append((query, params))

    async def executemany(self, query: str, params_seq: Iterable[Any]) -> None:
        self._state.executed_many.append((query, list(params_seq)))

    async def fetchone(self) -> Any:
        return self._state.fetchone_results.pop(0)

    async def fetchall(self) -> Any:
        return self._state.fetchall_result


class FakeState:
    def __init__(self) -> None:
        self.executed: list[tuple[str, Any]] = []
        self.executed_many: list[tuple[str, list[Any]]] = []
        self.fetchone_results: list[Any] = []
        self.fetchall_result: list[Any] = []
        self.rowcount = 0
        self.error: Exception | None = None
        self.connection_error: Exception | None = None
        self.transactions = 0
        self.opened = False
        self.closed = False
        self.open_error: Exception | None = None
        self.close_error: Exception | None = None


class FakeConnection:
    def __init__(self, state: FakeState) -> None:
        self._state = state

    @asynccontextmanager
    async def cursor(self) -> AsyncIterator[FakeCursor]:
        yield FakeCursor(self._state)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        self._state.transactions += 1
        yield


class FakePool:
    def __init__(self, state: FakeState) -> None:
        self._state = state

    async def open(self) -> None:
        if self._state.open_error is not None:
            raise self._state.open_error
        self._state.opened = True

    async def close(self) -> None:
        if self._state.close_error is not None:
            raise self._state.close_error
        self._state.closed = True

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[FakeConnection]:
        if self._state.connection_error is not None:
            raise self._state.connection_error
        yield FakeConnection(self._state)


@pytest.fixture
def state() -> FakeState:
    return FakeState()


@pytest.fixture
def store(state: FakeState) -> PostgresChunkStore:
    return PostgresChunkStore(FakePool(state), embedding_dimensions=DIMS)


def make_doc() -> ParsedDocument:
    return ParsedDocument(
        filename="a.pdf",
        content_hash=HASH,
        page_count=2,
        pages=(PageText(page_number=1, text="hello world"),),
    )


def make_chunks() -> list[TextChunk]:
    return [
        TextChunk(
            source_type="pdf", chunk_index=0, page_number=1, char_start=0, char_end=5, text="hello"
        ),
        TextChunk(
            source_type="pdf",
            chunk_index=1,
            page_number=None,
            char_start=6,
            char_end=11,
            text="world",
        ),
    ]


def doc_row(doc_id: UUID | None = None) -> tuple[Any, ...]:
    return (doc_id or uuid4(), "a.pdf", HASH, 2, CREATED)


def search_row(score: Any = 0.5) -> tuple[Any, ...]:
    return (uuid4(), uuid4(), "a.pdf", "pdf", 0, 1, 0, 5, "hello", score)


def test_postgres_store_satisfies_chunk_store_protocol(state: FakeState) -> None:
    store: ChunkStore = PostgresChunkStore(FakePool(state))
    assert store is not None


def test_package_exports_store_api() -> None:
    for name in (
        "StoreError",
        "SearchMode",
        "StoredDocument",
        "SearchResult",
        "ChunkStore",
        "FileStore",
        "LocalFileStore",
        "PostgresChunkStore",
        "load_init_sql",
    ):
        assert name in cited_rag.__all__
        assert hasattr(cited_rag, name)


async def test_ensure_schema_runs_init_sql_in_transaction(
    store: PostgresChunkStore, state: FakeState
) -> None:
    await store.ensure_schema()
    assert state.executed == [(load_init_sql(), None)]
    assert state.transactions == 1


async def test_save_document_inserts_document_and_chunks(
    store: PostgresChunkStore, state: FakeState
) -> None:
    doc_id = uuid4()
    state.fetchone_results = [None, doc_row(doc_id)]
    stored = await store.save_document(
        make_doc(), make_chunks(), [[0.1, 0.2, 0.3], (0.4, 0.5, 0.6)]
    )
    assert isinstance(stored, StoredDocument)
    assert stored.id == doc_id
    assert state.transactions == 1
    select_sql, select_params = state.executed[0]
    assert "FROM documents WHERE content_hash" in select_sql
    assert select_params == {"content_hash": HASH}
    insert_sql, insert_params = state.executed[1]
    assert "INSERT INTO documents" in insert_sql
    assert insert_params == {"filename": "a.pdf", "content_hash": HASH, "page_count": 2}
    chunk_sql, chunk_params = state.executed_many[0]
    assert "INSERT INTO chunks" in chunk_sql
    assert "%(embedding)s::vector" in chunk_sql
    assert [p["chunk_index"] for p in chunk_params] == [0, 1]
    assert all(p["document_id"] == doc_id for p in chunk_params)
    assert chunk_params[0]["embedding"] == [0.1, 0.2, 0.3]
    assert chunk_params[1]["embedding"] == [0.4, 0.5, 0.6]
    assert chunk_params[1]["page_number"] is None


async def test_save_document_is_idempotent_for_known_hash(
    store: PostgresChunkStore, state: FakeState
) -> None:
    existing_id = uuid4()
    state.fetchone_results = [doc_row(existing_id)]
    stored = await store.save_document(make_doc(), make_chunks(), [[0.0] * DIMS] * 2)
    assert stored.id == existing_id
    assert len(state.executed) == 1
    assert state.executed_many == []


async def test_save_document_fails_when_insert_returns_no_row(
    store: PostgresChunkStore, state: FakeState
) -> None:
    state.fetchone_results = [None, None]
    with pytest.raises(StoreError, match="returned no row"):
        await store.save_document(make_doc(), make_chunks(), [[0.0] * DIMS] * 2)
    assert state.executed_many == []


async def test_save_document_rejects_empty_chunks(store: PostgresChunkStore) -> None:
    with pytest.raises(StoreError, match="without chunks"):
        await store.save_document(make_doc(), [], [])


async def test_save_document_rejects_length_mismatch(store: PostgresChunkStore) -> None:
    with pytest.raises(StoreError, match="must match"):
        await store.save_document(make_doc(), make_chunks(), [[0.0] * DIMS])


async def test_save_document_rejects_wrong_dimensions(
    store: PostgresChunkStore, state: FakeState
) -> None:
    with pytest.raises(StoreError, match="3 dimensions"):
        await store.save_document(make_doc(), make_chunks(), [[0.0] * DIMS, [0.0] * (DIMS + 1)])
    assert state.executed == []


async def test_list_documents_maps_rows(store: PostgresChunkStore, state: FakeState) -> None:
    state.fetchall_result = [doc_row(), doc_row()]
    docs = await store.list_documents()
    assert len(docs) == 2
    assert docs[0].filename == "a.pdf"
    assert "ORDER BY created_at DESC" in state.executed[0][0]


async def test_list_documents_empty(store: PostgresChunkStore) -> None:
    assert await store.list_documents() == []


async def test_get_document_maps_row(store: PostgresChunkStore, state: FakeState) -> None:
    doc_id = uuid4()
    state.fetchone_results = [doc_row(doc_id)]
    doc = await store.get_document(doc_id)
    assert doc is not None
    assert doc.id == doc_id
    assert doc.filename == "a.pdf"
    sql, params = state.executed[0]
    assert "FROM documents WHERE id" in sql
    assert params == {"id": doc_id}


async def test_get_document_missing_returns_none(
    store: PostgresChunkStore, state: FakeState
) -> None:
    state.fetchone_results = [None]
    assert await store.get_document(uuid4()) is None


async def test_delete_document_true_and_false(store: PostgresChunkStore, state: FakeState) -> None:
    doc_id = uuid4()
    state.rowcount = 1
    assert await store.delete_document(doc_id) is True
    assert state.executed[0][1] == {"id": doc_id}
    state.rowcount = 0
    assert await store.delete_document(doc_id) is False
    assert state.transactions == 2


async def test_vector_search_maps_rows(store: PostgresChunkStore, state: FakeState) -> None:
    state.fetchall_result = [search_row(0.9)]
    results = await store.search(query_text="", query_embedding=[0.1, 0.2, 0.3], mode="vector")
    assert len(results) == 1
    assert results[0].score == 0.9
    assert results[0].source_type == "pdf"
    sql, params = state.executed[0]
    assert "<=>" in sql
    assert params["top_k"] == 5
    assert params["query_embedding"] == [0.1, 0.2, 0.3]


async def test_keyword_search_does_not_need_embedding(
    store: PostgresChunkStore, state: FakeState
) -> None:
    state.fetchall_result = [search_row()]
    results = await store.search(query_text="cats", mode="keyword", top_k=2)
    assert len(results) == 1
    sql, params = state.executed[0]
    assert "plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')::tsquery" in sql
    assert params == {"query_text": "cats", "top_k": 2}


async def test_hybrid_search_is_default_and_passes_filters(
    store: PostgresChunkStore, state: FakeState
) -> None:
    doc_id = uuid4()
    state.fetchall_result = [search_row(Decimal("0.0327868852"))]
    results = await store.search(
        query_text="cats",
        query_embedding=[0.1, 0.2, 0.3],
        document_ids=[doc_id],
        source_types=["pdf"],
        rrf_k=10,
        top_k=3,
    )
    assert results[0].score == pytest.approx(0.0327868852)
    sql, params = state.executed[0]
    assert "FULL OUTER JOIN" in sql
    assert "plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')::tsquery" in sql
    assert params["query_text"] == "cats"
    assert params["rrf_k"] == 10
    assert params["candidate_limit"] == 12
    assert params["document_ids"] == [doc_id]
    assert params["source_types"] == ["pdf"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"top_k": 0}, "top_k"),
        ({"rrf_k": 0}, "rrf_k"),
        ({"mode": "keyword", "query_text": "  "}, "blank"),
        ({"mode": "hybrid", "query_text": ""}, "blank"),
        ({"mode": "vector", "query_embedding": None}, "required"),
        ({"mode": "hybrid", "query_embedding": None}, "required"),
        ({"mode": "vector", "query_embedding": [0.1]}, "3 dimensions"),
        ({"mode": "hybrid", "query_embedding": [0.1] * 4}, "3 dimensions"),
    ],
)
async def test_search_validation_errors(
    store: PostgresChunkStore, state: FakeState, kwargs: dict[str, Any], message: str
) -> None:
    arguments: dict[str, Any] = {"query_text": "cats", "query_embedding": [0.1, 0.2, 0.3]}
    arguments.update(kwargs)
    with pytest.raises(StoreError, match=message):
        await store.search(**arguments)
    assert state.executed == []


@pytest.mark.parametrize(
    "error",
    [
        psycopg.OperationalError(f"connection to {SECRET_DSN} failed: password hunter2"),
        psycopg.errors.UniqueViolation(f"duplicate key for {SECRET_DSN}"),
    ],
)
async def test_driver_errors_become_credential_free_store_errors(
    store: PostgresChunkStore, state: FakeState, error: psycopg.Error
) -> None:
    state.error = error
    operations = [
        store.ensure_schema(),
        store.save_document(make_doc(), make_chunks(), [[0.0] * DIMS] * 2),
        store.list_documents(),
        store.get_document(uuid4()),
        store.delete_document(uuid4()),
        store.search(query_text="cats", query_embedding=[0.1, 0.2, 0.3]),
    ]
    for operation in operations:
        with pytest.raises(StoreError) as excinfo:
            await operation
        message = str(excinfo.value)
        assert message == f"Database operation failed: {type(error).__name__}"
        assert "hunter2" not in message
        assert "internal.example" not in message
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__suppress_context__


async def test_pool_errors_become_store_errors(store: PostgresChunkStore, state: FakeState) -> None:
    state.connection_error = PoolTimeout("couldn't get a connection after 30s")
    with pytest.raises(StoreError, match="PoolTimeout"):
        await store.list_documents()


async def test_context_manager_opens_and_closes_pool(state: FakeState) -> None:
    store = PostgresChunkStore(FakePool(state))
    async with store as entered:
        assert entered is store
        assert state.opened
        assert not state.closed
    assert state.closed


async def test_open_and_close_errors_are_mapped(state: FakeState) -> None:
    state.open_error = psycopg.OperationalError(SECRET_DSN)
    with pytest.raises(StoreError, match="OperationalError") as excinfo:
        async with PostgresChunkStore(FakePool(state)):
            pass  # pragma: no cover
    assert "hunter2" not in str(excinfo.value)
    state.open_error = None
    state.close_error = psycopg.OperationalError(SECRET_DSN)
    with pytest.raises(StoreError, match="OperationalError"):
        await PostgresChunkStore(FakePool(state)).aclose()


class RecordingPool:
    instances: ClassVar[list[RecordingPool]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        RecordingPool.instances.append(self)


@pytest.fixture
def recording_pool(monkeypatch: pytest.MonkeyPatch) -> type[RecordingPool]:
    RecordingPool.instances = []
    monkeypatch.setattr(postgres, "AsyncConnectionPool", RecordingPool)
    return RecordingPool


def test_from_dsn_builds_closed_pool_with_defaults(recording_pool: type[RecordingPool]) -> None:
    store = PostgresChunkStore.from_dsn(SECRET_DSN)
    assert isinstance(store, PostgresChunkStore)
    kwargs = recording_pool.instances[0].kwargs
    assert kwargs == {
        "conninfo": SECRET_DSN,
        "min_size": 1,
        "max_size": 5,
        "timeout": 30.0,
        "open": False,
        "configure": postgres._configure_connection,
        "kwargs": {"prepare_threshold": None},
    }


def test_from_dsn_passes_custom_pool_settings(recording_pool: type[RecordingPool]) -> None:
    PostgresChunkStore.from_dsn(
        SECRET_DSN, embedding_dimensions=4, min_size=2, max_size=3, timeout=1.5
    )
    kwargs = recording_pool.instances[0].kwargs
    assert (kwargs["min_size"], kwargs["max_size"], kwargs["timeout"]) == (2, 3, 1.5)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dsn": ""},
        {"dsn": "   "},
        {"dsn": SECRET_DSN, "embedding_dimensions": 0},
        {"dsn": SECRET_DSN, "min_size": 0},
        {"dsn": SECRET_DSN, "max_size": 0},
        {"dsn": SECRET_DSN, "min_size": 3, "max_size": 2},
        {"dsn": SECRET_DSN, "timeout": 0},
    ],
)
def test_from_dsn_validation(recording_pool: type[RecordingPool], kwargs: dict[str, Any]) -> None:
    with pytest.raises(StoreError) as excinfo:
        PostgresChunkStore.from_dsn(**kwargs)
    assert "hunter2" not in str(excinfo.value)
    assert recording_pool.instances == []


class FakeVectorConnection:
    def __init__(self) -> None:
        self.rolled_back = False

    async def rollback(self) -> None:
        self.rolled_back = True


async def test_configure_connection_registers_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[Any] = []

    async def fake_register(conn: Any) -> None:
        registered.append(conn)

    monkeypatch.setattr(postgres, "register_vector_async", fake_register)
    conn = FakeVectorConnection()
    await postgres._configure_connection(conn)  # type: ignore[arg-type]
    assert registered == [conn]
    assert conn.rolled_back


async def test_configure_connection_tolerates_missing_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_register(conn: Any) -> None:
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(postgres, "register_vector_async", fake_register)
    conn = FakeVectorConnection()
    await postgres._configure_connection(conn)  # type: ignore[arg-type]
    assert conn.rolled_back
