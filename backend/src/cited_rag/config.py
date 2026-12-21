"""Settings from the environment, and wiring of the production service."""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from cited_rag.providers.ollama_chat import OllamaChatModel
from cited_rag.providers.ollama_embed import OllamaEmbedder
from cited_rag.rag.service import RagService
from cited_rag.store.files import LocalFileStore
from cited_rag.store.postgres import PostgresChunkStore

ServiceFactory = Callable[[], AbstractAsyncContextManager[RagService]]

# Commands usually run inside backend/, so the repo-root .env is checked first; a backend/.env
# overrides it.
_ENV_FILES = ("../.env", ".env")


class ApiSettings(BaseSettings):
    """Settings the HTTP app needs at import time. None are required."""

    model_config = SettingsConfigDict(env_file=_ENV_FILES, extra="ignore")

    cors_origins: list[str] = ["http://localhost:3000"]


class Settings(ApiSettings):
    """Full application settings."""

    database_url: str
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_chat_model: str = "qwen3.5:4b"
    ollama_num_ctx: int = 8192
    embedding_dimensions: int = 768
    upload_dir: Path = Path("../data/uploads")


def load_settings() -> Settings:
    """Load settings from the environment and env files.

    Raises ``pydantic.ValidationError`` when a value is missing or invalid.
    """
    return Settings()  # type: ignore[call-arg]  # database_url is read from the environment


@asynccontextmanager
async def create_service_context(settings: Settings) -> AsyncIterator[RagService]:
    """Open the store and model clients, yield a service, and close them all on exit."""
    async with AsyncExitStack() as stack:
        store = await stack.enter_async_context(
            PostgresChunkStore.from_dsn(
                settings.database_url, embedding_dimensions=settings.embedding_dimensions
            )
        )
        await store.ensure_schema()
        embedder = await stack.enter_async_context(
            OllamaEmbedder(
                base_url=settings.ollama_base_url,
                model=settings.ollama_embed_model,
                dimensions=settings.embedding_dimensions,
            )
        )
        chat_model = await stack.enter_async_context(
            OllamaChatModel(
                base_url=settings.ollama_base_url,
                model=settings.ollama_chat_model,
                num_ctx=settings.ollama_num_ctx,
            )
        )
        yield RagService(
            store, embedder, chat_model, file_store=LocalFileStore(settings.upload_dir)
        )
