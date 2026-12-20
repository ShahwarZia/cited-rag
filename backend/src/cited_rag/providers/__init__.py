"""Model provider interfaces and implementations."""

from cited_rag.errors import ProviderError
from cited_rag.providers.base import ChatMessage, ChatModel, ChatResponse, ChatRole, Embedder
from cited_rag.providers.ollama_chat import OllamaChatModel
from cited_rag.providers.ollama_embed import OllamaEmbedder

__all__ = [
    "ChatMessage",
    "ChatModel",
    "ChatResponse",
    "ChatRole",
    "Embedder",
    "OllamaChatModel",
    "OllamaEmbedder",
    "ProviderError",
]
