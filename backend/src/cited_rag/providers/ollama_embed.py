"""Ollama embedding client (/api/embed)."""

from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from cited_rag.errors import ProviderError
from cited_rag.providers._ollama_http import OllamaHttpClient


class OllamaEmbedder:
    """Embedder backed by a local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        dimensions: int = 768,
        document_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
        batch_size: int = 32,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._model = model
        self._dimensions = dimensions
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        self._http = OllamaHttpClient(base_url=base_url, timeout=timeout, transport=transport)

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._http.aclose()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("texts must not contain blank strings")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed([f"{self._document_prefix}{text}" for text in batch]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("text must not be blank")
        return (await self._embed([f"{self._query_prefix}{text}"]))[0]

    async def _embed(self, inputs: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self._model, "input": inputs, "truncate": False}
        data = await self._http.post_json("/api/embed", payload)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise ProviderError("Provider returned an unexpected number of embeddings")
        return [self._validate_vector(vector) for vector in embeddings]

    def _validate_vector(self, vector: object) -> list[float]:
        if not isinstance(vector, list) or len(vector) != self._dimensions:
            raise ProviderError(f"Provider returned an embedding that is not {self._dimensions}-d")
        result: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ProviderError("Provider returned a non-numeric embedding value")
            result.append(float(value))
        return result
