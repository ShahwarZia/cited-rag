import json
import logging
from typing import Any

import httpx
import pytest

import cited_rag
from cited_rag.errors import ProviderError
from cited_rag.providers.base import ChatMessage, ChatModel
from cited_rag.providers.ollama_chat import OllamaChatModel

pytestmark = pytest.mark.anyio

MESSAGES = [ChatMessage(role="system", content="be brief"), ChatMessage(role="user", content="hi")]


def _model(handler: Any, **kwargs: Any) -> OllamaChatModel:
    return OllamaChatModel(transport=httpx.MockTransport(handler), **kwargs)


def _reply(body: dict[str, Any], requests: list[dict[str, Any]] | None = None) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    return handle


def test_satisfies_protocol() -> None:
    model: ChatModel = OllamaChatModel()
    assert model is not None


def test_package_exports() -> None:
    for name in (
        "ProviderError",
        "ChatRole",
        "ChatMessage",
        "ChatResponse",
        "Embedder",
        "ChatModel",
        "OllamaEmbedder",
        "OllamaChatModel",
    ):
        assert name in cited_rag.__all__
        assert hasattr(cited_rag, name)


async def test_default_payload() -> None:
    requests: list[dict[str, Any]] = []
    async with _model(_reply({"message": {"content": "yo"}}, requests)) as model:
        await model.generate(MESSAGES)
    assert requests == [
        {
            "model": "qwen3.5:4b",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
            "stream": False,
            "think": False,
            "options": {"num_ctx": 8192, "temperature": 0.0},
        }
    ]


async def test_optional_payload_fields() -> None:
    requests: list[dict[str, Any]] = []
    schema = {"type": "object"}
    async with _model(
        _reply({"message": {"content": "{}"}}, requests), num_ctx=1000, think=True
    ) as model:
        await model.generate(MESSAGES, response_schema=schema, temperature=0.5, max_tokens=64)
    assert requests[0]["format"] == schema
    assert requests[0]["think"] is True
    assert requests[0]["options"] == {"num_ctx": 1000, "temperature": 0.5, "num_predict": 64}


async def test_full_response_parsing() -> None:
    body = {
        "model": "served-model",
        "message": {"role": "assistant", "content": "answer"},
        "done_reason": "stop",
        "prompt_eval_count": 10,
        "eval_count": 5,
    }
    async with _model(_reply(body)) as model:
        response = await model.generate(MESSAGES)
    assert response.content == "answer"
    assert response.model == "served-model"
    assert response.done_reason == "stop"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 5


async def test_minimal_response_uses_defaults() -> None:
    body = {"message": {"content": "answer"}, "done_reason": 3, "eval_count": True}
    async with _model(_reply(body)) as model:
        response = await model.generate(MESSAGES)
    assert response.model == "qwen3.5:4b"
    assert response.done_reason is None
    assert response.prompt_tokens is None
    assert response.completion_tokens is None


async def test_truncation_warning(caplog: pytest.LogCaptureFixture) -> None:
    body = {"message": {"content": "x"}, "prompt_eval_count": 52}
    async with _model(_reply(body), num_ctx=100) as model:
        with caplog.at_level(logging.WARNING, logger="cited_rag.providers.ollama_chat"):
            await model.generate(MESSAGES)
    assert "truncated" in caplog.text


async def test_no_warning_below_threshold(caplog: pytest.LogCaptureFixture) -> None:
    body = {"message": {"content": "x"}, "prompt_eval_count": 51}
    async with _model(_reply(body), num_ctx=100) as model:
        with caplog.at_level(logging.WARNING, logger="cited_rag.providers.ollama_chat"):
            await model.generate(MESSAGES)
    assert caplog.text == ""


@pytest.mark.parametrize(
    "kwargs",
    [{"base_url": ""}, {"model": " "}, {"num_ctx": 0}, {"timeout": -1.0}],
)
def test_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        OllamaChatModel(**kwargs)


@pytest.mark.parametrize(
    ("messages", "kwargs"),
    [
        ([], {}),
        (MESSAGES, {"temperature": -0.1}),
        (MESSAGES, {"max_tokens": 0}),
    ],
)
async def test_bad_generate_params(messages: list[ChatMessage], kwargs: dict[str, Any]) -> None:
    requests: list[dict[str, Any]] = []
    async with _model(_reply({"message": {"content": "x"}}, requests)) as model:
        with pytest.raises(ValueError):
            await model.generate(messages, **kwargs)
    assert requests == []


async def test_http_error() -> None:
    model = _model(lambda request: httpx.Response(500, text="boom"))
    with pytest.raises(ProviderError) as info:
        await model.generate(MESSAGES)
    assert info.value.status_code == 500
    await model.aclose()


async def test_transport_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    model = _model(handle)
    with pytest.raises(ProviderError, match="ConnectError"):
        await model.generate(MESSAGES)
    await model.aclose()


@pytest.mark.parametrize(
    "body",
    [{}, {"message": "text"}, {"message": {}}, {"message": {"content": 5}}],
)
async def test_malformed_response(body: dict[str, Any]) -> None:
    model = _model(_reply(body))
    with pytest.raises(ProviderError, match="malformed"):
        await model.generate(MESSAGES)
    await model.aclose()


async def test_context_manager_closes_client() -> None:
    model = _model(_reply({"message": {"content": "x"}}))
    async with model:
        pass
    with pytest.raises(RuntimeError):
        await model.generate(MESSAGES)
