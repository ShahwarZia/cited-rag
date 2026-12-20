"""Ollama chat client (/api/chat)."""

import logging
from collections.abc import Sequence
from types import TracebackType
from typing import Any, Self

import httpx

from cited_rag.errors import ProviderError
from cited_rag.providers._ollama_http import OllamaHttpClient
from cited_rag.providers.base import ChatMessage, ChatResponse

logger = logging.getLogger(__name__)


def _optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class OllamaChatModel:
    """ChatModel backed by a local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        num_ctx: int = 8192,
        think: bool = False,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if num_ctx <= 0:
            raise ValueError("num_ctx must be positive")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._model = model
        self._num_ctx = num_ctx
        self._think = think
        self._http = OllamaHttpClient(base_url=base_url, timeout=timeout, transport=transport)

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

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        if not messages:
            raise ValueError("messages must not be empty")
        if temperature < 0:
            raise ValueError("temperature must not be negative")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        options: dict[str, Any] = {"num_ctx": self._num_ctx, "temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": self._think,
            "options": options,
        }
        if response_schema is not None:
            payload["format"] = response_schema

        data = await self._http.post_json("/api/chat", payload)
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderError("Provider returned a malformed chat response")

        prompt_tokens = _optional_int(data.get("prompt_eval_count"))
        if prompt_tokens is not None and prompt_tokens >= self._num_ctx // 2 + 2:
            logger.warning(
                "Prompt used %d tokens with num_ctx=%d; Ollama may have truncated the input",
                prompt_tokens,
                self._num_ctx,
            )
        model = data.get("model")
        done_reason = data.get("done_reason")
        return ChatResponse(
            content=content,
            model=model if isinstance(model, str) else self._model,
            done_reason=done_reason if isinstance(done_reason, str) else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=_optional_int(data.get("eval_count")),
        )
