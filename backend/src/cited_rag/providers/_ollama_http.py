"""Shared async HTTP helper for Ollama clients."""

from types import TracebackType
from typing import Any, Self

import httpx

from cited_rag.errors import ProviderError


class OllamaHttpClient:
    """Thin wrapper around httpx.AsyncClient that maps failures to ProviderError."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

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
        """Close the underlying client."""
        await self._client.aclose()

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a JSON payload and return the JSON object response."""
        try:
            response = await self._client.post(path, json=payload)
        except httpx.HTTPError as error:
            # Only the exception class name is surfaced: str(error) may embed the URL.
            raise ProviderError(f"Provider request failed: {type(error).__name__}") from None
        if not response.is_success:
            raise ProviderError(
                f"Provider returned HTTP {response.status_code}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError:
            raise ProviderError("Provider returned invalid JSON") from None
        if not isinstance(data, dict):
            raise ProviderError("Provider returned a non-object JSON response")
        return data
