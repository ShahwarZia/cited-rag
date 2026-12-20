import json

import httpx
import pytest

from cited_rag.errors import ProviderError
from cited_rag.providers._ollama_http import OllamaHttpClient

pytestmark = pytest.mark.anyio

BASE_URL = "http://secret-host.invalid:11434"


def _client(handler: httpx.MockTransport) -> OllamaHttpClient:
    return OllamaHttpClient(base_url=BASE_URL, timeout=5.0, transport=handler)


async def test_post_json_success() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    async with _client(httpx.MockTransport(handle)) as client:
        assert await client.post_json("/api/x", {"a": 1}) == {"ok": True}
    assert seen[0].url.path == "/api/x"
    assert json.loads(seen[0].content) == {"a": 1}


async def test_transport_error_hides_url() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect to {request.url}")

    client = _client(httpx.MockTransport(handle))
    with pytest.raises(ProviderError) as info:
        await client.post_json("/api/x", {})
    await client.aclose()
    assert "secret-host" not in str(info.value)
    assert "ConnectError" in str(info.value)


async def test_timeout_maps_to_provider_error() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    client = _client(httpx.MockTransport(handle))
    with pytest.raises(ProviderError, match="ReadTimeout"):
        await client.post_json("/api/x", {})
    await client.aclose()


async def test_non_2xx_records_status_code() -> None:
    client = _client(httpx.MockTransport(lambda request: httpx.Response(500, text="no")))
    with pytest.raises(ProviderError) as info:
        await client.post_json("/api/x", {})
    await client.aclose()
    assert info.value.status_code == 500
    assert "secret-host" not in str(info.value)


async def test_invalid_json() -> None:
    client = _client(httpx.MockTransport(lambda request: httpx.Response(200, text="not json")))
    with pytest.raises(ProviderError, match="invalid JSON"):
        await client.post_json("/api/x", {})
    await client.aclose()


async def test_non_object_json() -> None:
    client = _client(httpx.MockTransport(lambda request: httpx.Response(200, json=[1, 2])))
    with pytest.raises(ProviderError, match="non-object"):
        await client.post_json("/api/x", {})
    await client.aclose()


async def test_context_manager_closes_client() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    client = _client(transport)
    async with client:
        pass
    with pytest.raises(RuntimeError):
        await client.post_json("/api/x", {})
