from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pytest
from pydantic import ValidationError

from cited_rag import config
from cited_rag.config import ApiSettings, Settings, create_service_context, load_settings
from cited_rag.rag.service import RagService
from cited_rag.store.files import LocalFileStore
from cited_rag.store.postgres import PostgresChunkStore

pytestmark = pytest.mark.usefixtures("isolated_env")


def test_missing_database_url_raises() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        load_settings()


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/db")
    settings = load_settings()
    assert settings.database_url == "postgresql://u:p@h/db"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert settings.ollama_chat_model == "qwen3.5:4b"
    assert settings.ollama_num_ctx == 8192
    assert settings.embedding_dimensions == 768
    assert settings.upload_dir == Path("../data/uploads")
    assert settings.cors_origins == ["http://localhost:3000"]


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "dsn")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "other")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("UPLOAD_DIR", "/srv/pdfs")
    monkeypatch.setenv("CORS_ORIGINS", '["https://a.example", "https://b.example"]')
    settings = load_settings()
    assert settings.ollama_chat_model == "other"
    assert settings.ollama_num_ctx == 4096
    assert settings.upload_dir == Path("/srv/pdfs")
    assert settings.cors_origins == ["https://a.example", "https://b.example"]


def test_reads_repo_root_env_and_local_env_overrides(isolated_env: Path) -> None:
    (isolated_env.parent / ".env").write_text(
        "DATABASE_URL=root-dsn\nOLLAMA_EMBED_MODEL=root-embed\nUNRELATED=1\n"
    )
    assert load_settings().database_url == "root-dsn"
    (isolated_env / ".env").write_text("DATABASE_URL=local-dsn\n")
    settings = load_settings()
    assert settings.database_url == "local-dsn"
    assert settings.ollama_embed_model == "root-embed"


def test_api_settings_need_no_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ApiSettings().cors_origins == ["http://localhost:3000"]
    monkeypatch.setenv("CORS_ORIGINS", '["https://app.example"]')
    assert ApiSettings().cors_origins == ["https://app.example"]


class _Closable:
    def __init__(self, events: list[str], name: str, **kwargs: Any) -> None:
        self.events = events
        self.name = name
        self.kwargs = kwargs

    async def __aenter__(self) -> Self:
        self.events.append(f"open {self.name}")
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.events.append(f"close {self.name}")


class _FakeStore(_Closable):
    async def ensure_schema(self) -> None:
        self.events.append("ensure_schema")


def _patch(monkeypatch: pytest.MonkeyPatch, events: list[str], *, fail_chat: bool = False) -> None:
    def from_dsn(dsn: str, **kwargs: Any) -> _FakeStore:
        return _FakeStore(events, "store", dsn=dsn, **kwargs)

    def embedder(**kwargs: Any) -> _Closable:
        return _Closable(events, "embedder", **kwargs)

    def chat(**kwargs: Any) -> _Closable:
        if fail_chat:
            raise ValueError("bad chat config")
        return _Closable(events, "chat", **kwargs)

    monkeypatch.setattr(PostgresChunkStore, "from_dsn", from_dsn)
    monkeypatch.setattr(config, "OllamaEmbedder", embedder)
    monkeypatch.setattr(config, "OllamaChatModel", chat)


def _settings() -> Settings:
    return Settings(
        database_url="dsn",
        ollama_base_url="http://ollama:1",
        ollama_embed_model="emb",
        ollama_chat_model="chat",
        ollama_num_ctx=1024,
        embedding_dimensions=8,
        upload_dir=Path("uploads-under-test"),
    )


@pytest.mark.anyio
async def test_create_service_context_wires_and_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    _patch(monkeypatch, events)
    async with create_service_context(_settings()) as service:
        assert isinstance(service, RagService)
        store, embedder, chat = service._store, service._embedder, service._chat_model
        assert isinstance(store, _FakeStore)
        assert isinstance(embedder, _Closable)
        assert isinstance(chat, _Closable)
        assert store.kwargs == {"dsn": "dsn", "embedding_dimensions": 8}
        assert embedder.kwargs == {"base_url": "http://ollama:1", "model": "emb", "dimensions": 8}
        assert chat.kwargs == {"base_url": "http://ollama:1", "model": "chat", "num_ctx": 1024}
        file_store = service._file_store
        assert isinstance(file_store, LocalFileStore)
        assert file_store._root == Path("uploads-under-test")
        events.append("use")
    assert events == [
        "open store",
        "ensure_schema",
        "open embedder",
        "open chat",
        "use",
        "close chat",
        "close embedder",
        "close store",
    ]


@pytest.mark.anyio
async def test_create_service_context_cleans_up_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _patch(monkeypatch, events, fail_chat=True)
    with pytest.raises(ValueError, match="bad chat config"):
        async with create_service_context(_settings()):
            pass
    assert events == [
        "open store",
        "ensure_schema",
        "open embedder",
        "close embedder",
        "close store",
    ]
