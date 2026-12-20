import pytest
from pydantic import ValidationError

from cited_rag.errors import CitedRagError, ProviderError
from cited_rag.providers.base import ChatMessage, ChatResponse


def test_chat_message_valid() -> None:
    message = ChatMessage(role="user", content="hi")
    assert message.role == "user"
    assert message.content == "hi"


def test_chat_message_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="")


def test_chat_message_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="tool", content="hi")  # type: ignore[arg-type]


def test_chat_message_is_frozen() -> None:
    message = ChatMessage(role="user", content="hi")
    with pytest.raises(ValidationError):
        message.content = "other"


def test_chat_response_defaults() -> None:
    response = ChatResponse(content="ok", model="m")
    assert response.done_reason is None
    assert response.prompt_tokens is None
    assert response.completion_tokens is None


def test_chat_response_is_frozen() -> None:
    response = ChatResponse(content="ok", model="m")
    with pytest.raises(ValidationError):
        response.content = "other"


def test_provider_error_hierarchy_and_default_status() -> None:
    error = ProviderError("boom")
    assert isinstance(error, CitedRagError)
    assert error.status_code is None
    assert str(error) == "boom"


def test_provider_error_status_code() -> None:
    assert ProviderError("boom", status_code=503).status_code == 503
