"""Model-neutral provider contracts."""

from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ChatRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """A single chat message."""

    model_config = ConfigDict(frozen=True)

    role: ChatRole
    content: str = Field(min_length=1)


class ChatResponse(BaseModel):
    """A chat completion result."""

    model_config = ConfigDict(frozen=True)

    content: str
    model: str
    done_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Embedder(Protocol):
    """Turns text into embedding vectors."""

    @property
    def dimensions(self) -> int:
        """Length of every returned vector."""
        ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document texts, preserving order."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...


class ChatModel(Protocol):
    """Generates chat completions."""

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        """Generate a reply, optionally constrained to a JSON schema."""
        ...
