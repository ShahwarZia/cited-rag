import json
from typing import Any

import httpx
import pytest

from cited_rag.errors import ProviderError
from cited_rag.providers.base import Embedder
from cited_rag.providers.ollama_embed import OllamaEmbedder

pytestmark = pytest.mark.anyio

DIMS = 3


def _embedder(handler: Any, *, batch_size: int = 32, dimensions: int = DIMS) -> OllamaEmbedder:
    return OllamaEmbedder(
        dimensions=dimensions,
        batch_size=batch_size,
        transport=httpx.MockTransport(handler),
    )


def _echo(requests: list[dict[str, Any]]) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 3] for _ in body["input"]]})

    return handle


def test_satisfies_protocol() -> None:
    embedder: Embedder = OllamaEmbedder()
    assert embedder.dimensions == 768


async def test_embed_documents_batches_and_prefixes() -> None:
    requests: list[dict[str, Any]] = []
    async with _embedder(_echo(requests), batch_size=2) as embedder:
        vectors = await embedder.embed_documents(["a", "b", "c"])
    assert vectors == [[0.1, 0.2, 3.0]] * 3
    assert [r["input"] for r in requests] == [
        ["search_document: a", "search_document: b"],
        ["search_document: c"],
    ]
    assert all(r["truncate"] is False and r["model"] == "nomic-embed-text" for r in requests)


async def test_embed_query_uses_query_prefix() -> None:
    requests: list[dict[str, Any]] = []
    async with _embedder(_echo(requests)) as embedder:
        vector = await embedder.embed_query("hello")
    assert vector == [0.1, 0.2, 3.0]
    assert requests == [
        {"model": "nomic-embed-text", "input": ["search_query: hello"], "truncate": False}
    ]


async def test_empty_input_makes_no_request() -> None:
    requests: list[dict[str, Any]] = []
    async with _embedder(_echo(requests)) as embedder:
        assert await embedder.embed_documents([]) == []
    assert requests == []


async def test_blank_document_rejected() -> None:
    requests: list[dict[str, Any]] = []
    async with _embedder(_echo(requests)) as embedder:
        with pytest.raises(ValueError, match="blank"):
            await embedder.embed_documents(["ok", "  "])
    assert requests == []


async def test_blank_query_rejected() -> None:
    async with _embedder(_echo([])) as embedder:
        with pytest.raises(ValueError, match="blank"):
            await embedder.embed_query("")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": " "},
        {"model": ""},
        {"dimensions": 0},
        {"batch_size": 0},
        {"timeout": 0},
    ],
)
def test_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        OllamaEmbedder(**kwargs)


async def test_http_error_maps_to_provider_error() -> None:
    embedder = _embedder(lambda request: httpx.Response(503, text="down"))
    with pytest.raises(ProviderError) as info:
        await embedder.embed_query("q")
    assert info.value.status_code == 503
    await embedder.aclose()


async def test_transport_error_maps_to_provider_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    embedder = _embedder(handle)
    with pytest.raises(ProviderError, match="ConnectError"):
        await embedder.embed_query("q")
    await embedder.aclose()


async def test_bad_json() -> None:
    embedder = _embedder(lambda request: httpx.Response(200, text="oops"))
    with pytest.raises(ProviderError, match="invalid JSON"):
        await embedder.embed_query("q")
    await embedder.aclose()


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"embeddings": "nope"},
        {"embeddings": []},
        {"embeddings": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]},
    ],
)
async def test_count_mismatch(body: dict[str, Any]) -> None:
    embedder = _embedder(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderError, match="number of embeddings"):
        await embedder.embed_query("q")
    await embedder.aclose()


@pytest.mark.parametrize("vector", [[1.0, 2.0], "abc", [1.0, 2.0, 3.0, 4.0]])
async def test_dimension_mismatch(vector: Any) -> None:
    embedder = _embedder(lambda request: httpx.Response(200, json={"embeddings": [vector]}))
    with pytest.raises(ProviderError, match="3-d"):
        await embedder.embed_query("q")
    await embedder.aclose()


@pytest.mark.parametrize("vector", [[1.0, "x", 3.0], [1.0, True, 3.0], [1.0, None, 3.0]])
async def test_non_numeric_values(vector: list[Any]) -> None:
    embedder = _embedder(lambda request: httpx.Response(200, json={"embeddings": [vector]}))
    with pytest.raises(ProviderError, match="non-numeric"):
        await embedder.embed_query("q")
    await embedder.aclose()


async def test_context_manager_closes_client() -> None:
    embedder = _embedder(_echo([]))
    async with embedder:
        pass
    with pytest.raises(RuntimeError):
        await embedder.embed_query("q")
