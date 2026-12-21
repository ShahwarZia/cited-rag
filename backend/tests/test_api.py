import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fakes import Harness, answer_json, make_result
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pdf_builder import build_pdf
from pydantic import ValidationError

from cited_rag import api
from cited_rag.api import AskRequest, create_app
from cited_rag.config import Settings
from cited_rag.errors import PdfIngestionError, ProviderError, StoreError
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.rag.service import RagService
from cited_rag.store.base import StoredDocument

SECRET = "postgresql://user:hunter2@db.internal:5432/x http://10.0.0.5:11434"


@pytest.fixture
def harness() -> Harness:
    return Harness()


@pytest.fixture
def client(harness: Harness) -> Iterator[TestClient]:
    with TestClient(create_app(harness.factory)) as test_client:
        yield test_client


def test_lifespan_opens_and_closes_service(harness: Harness) -> None:
    with TestClient(create_app(harness.factory)) as test_client:
        assert harness.opened == 1
        assert test_client.get("/health").json() == {"status": "ok"}
    assert harness.closed == 1


def test_upload_list_and_delete(client: TestClient, harness: Harness) -> None:
    pdf = build_pdf(["Uploaded text"])
    response = client.post("/documents", files={"file": ("C:\\Users\\me\\doc.pdf", pdf)})
    assert response.status_code == 201
    body = response.json()
    assert body["chunk_count"] == 1
    assert body["document"]["filename"] == "doc.pdf"
    document_id = body["document"]["id"]

    listed = client.get("/documents")
    assert listed.status_code == 200
    assert [d["id"] for d in listed.json()] == [document_id]

    deleted = client.delete(f"/documents/{document_id}")
    assert deleted.status_code == 204
    assert deleted.content == b""
    missing = client.delete(f"/documents/{document_id}")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Document not found"}


def _upload(client: TestClient, filename: str, pdf: bytes) -> str:
    response = client.post("/documents", files={"file": (filename, pdf)})
    assert response.status_code == 201
    return str(response.json()["document"]["id"])


def test_get_document_file_serves_the_original_pdf(client: TestClient) -> None:
    pdf = build_pdf(["Serve this PDF"])
    document_id = _upload(client, "report.pdf", pdf)
    response = client.get(f"/documents/{document_id}/file")
    assert response.status_code == 200
    assert response.content == pdf
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-disposition"] == 'inline; filename="report.pdf"'


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ('we"ird\\name.pdf', "weirdname.pdf"),
        ("résumé-日本.pdf", "rsum-.pdf"),
        ("日本語.pdf", ".pdf"),
        ("日本語", "document.pdf"),
        ('""', "document.pdf"),
        ("tab\tname.pdf", "tabname.pdf"),
    ],
)
def test_get_document_file_sanitizes_content_disposition(
    client: TestClient, harness: Harness, filename: str, expected: str
) -> None:
    # Seeded directly: the multipart layer percent-encodes quotes and tabs in upload names.
    document = StoredDocument(
        id=uuid4(),
        filename=filename,
        content_hash="a" * 64,
        page_count=1,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    harness.store.documents[document.id] = document
    harness.files.files[document.id] = build_pdf(["Text"])
    response = client.get(f"/documents/{document.id}/file")
    assert response.status_code == 200
    assert response.headers["content-disposition"] == f'inline; filename="{expected}"'


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("a\r\nX-Injected: 1.pdf", "aX-Injected: 1.pdf"),
        ("  padded.pdf  ", "padded.pdf"),
        ("\x00\x1f\x7f", "document.pdf"),
        ("", "document.pdf"),
    ],
)
def test_inline_disposition_strips_unsafe_characters(filename: str, expected: str) -> None:
    assert api._inline_disposition(filename) == f'inline; filename="{expected}"'


def test_get_document_file_unknown_document_is_404(client: TestClient) -> None:
    response = client.get(f"/documents/{uuid4()}/file")
    assert response.status_code == 404
    assert response.json() == {"detail": "Document file not found"}


def test_get_document_file_missing_file_is_404(client: TestClient, harness: Harness) -> None:
    document_id = _upload(client, "a.pdf", build_pdf(["Text"]))
    harness.files.files.clear()
    response = client.get(f"/documents/{document_id}/file")
    assert response.status_code == 404
    assert response.json() == {"detail": "Document file not found"}


def test_get_document_file_gone_after_delete(client: TestClient, harness: Harness) -> None:
    document_id = _upload(client, "a.pdf", build_pdf(["Text"]))
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert harness.files.files == {}
    assert client.get(f"/documents/{document_id}/file").status_code == 404


def test_get_document_file_invalid_id_is_422(client: TestClient) -> None:
    assert client.get("/documents/not-a-uuid/file").status_code == 422


def test_get_document_file_store_error_is_503_without_leaking(
    client: TestClient, harness: Harness
) -> None:
    document_id = _upload(client, "a.pdf", build_pdf(["Text"]))
    harness.files.error = StoreError("File storage operation failed: /home/me/data/uploads/x.pdf")
    response = client.get(f"/documents/{document_id}/file")
    assert response.status_code == 503
    assert response.json() == {"detail": "Storage service error"}
    assert "/home/me" not in response.text


def test_upload_without_usable_filename_uses_fallback(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("/", build_pdf(["Text"]))})
    assert response.status_code == 201
    assert response.json()["document"]["filename"] == "upload.pdf"


def test_upload_with_empty_filename_is_not_a_file(client: TestClient) -> None:
    # Starlette treats a part with an empty filename as a plain form field.
    response = client.post("/documents", files={"file": ("", build_pdf(["Text"]))})
    assert response.status_code == 422


def test_upload_invalid_pdf_is_400(client: TestClient) -> None:
    response = client.post("/documents", files={"file": ("x.pdf", b"not a pdf")})
    assert response.status_code == 400
    assert response.json() == {"detail": "Could not read PDF file"}


def test_upload_missing_file_is_422(client: TestClient) -> None:
    assert client.post("/documents").status_code == 422


def test_upload_over_cap_is_413(
    client: TestClient, harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "DEFAULT_MAX_BYTES", 10)
    assert client.post("/documents", files={"file": ("a.pdf", b"x" * 10)}).status_code == 400
    response = client.post("/documents", files={"file": ("a.pdf", b"x" * 11)})
    assert response.status_code == 413
    assert response.json() == {"detail": "PDF file exceeds the 10 byte limit"}
    assert harness.store.saved == []


def test_ask_grounded(client: TestClient, harness: Harness) -> None:
    chunk = make_result("The sky is blue.", filename="sky.pdf", page_number=2)
    harness.store.results = [chunk]
    harness.chat.content = answer_json(True, "Blue.", [("S1", "sky is blue")])
    doc_id = uuid4()
    response = client.post(
        "/ask",
        json={
            "question": "What colour is the sky?",
            "mode": "vector",
            "top_k": 3,
            "document_ids": [str(doc_id)],
            "source_types": ["pdf"],
            "rrf_k": 7,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["answer"] == "Blue."
    assert body["mode"] == "vector"
    assert body["citations"][0]["chunk_id"] == str(chunk.chunk_id)
    assert body["citations"][0]["quote_verified"] is True
    search = harness.store.searches[0]
    assert (search["top_k"], search["rrf_k"], search["mode"]) == (3, 7, "vector")
    assert search["document_ids"] == [doc_id]
    assert search["source_types"] == ["pdf"]


def test_ask_defaults_and_refusal(client: TestClient, harness: Harness) -> None:
    response = client.post("/ask", json={"question": "Anything?"})
    assert response.status_code == 200
    assert response.json()["answer"] == NOT_FOUND_ANSWER
    assert response.json()["model"] is None
    search = harness.store.searches[0]
    assert (search["mode"], search["top_k"], search["rrf_k"]) == ("hybrid", 5, 60)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "q", "top_k": 0},
        {"question": "q", "top_k": 51},
        {"question": "q", "rrf_k": 0},
        {"question": "q", "mode": "fuzzy"},
        {"question": "q", "extra": 1},
    ],
)
def test_ask_request_validation_is_422(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/ask", json=body).status_code == 422


def test_service_value_error_is_422(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422
    assert response.json() == {"detail": "question must not be blank"}


def _validation_error() -> ValidationError:
    try:
        AskRequest.model_validate({"question": SECRET, "top_k": SECRET})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


@pytest.mark.parametrize(
    ("exc", "status", "detail"),
    [
        (ProviderError(f"failed {SECRET}"), 502, "Model provider error"),
        (StoreError(f"failed {SECRET}"), 503, "Storage service error"),
        (_validation_error(), 422, "Invalid request"),
    ],
)
def test_domain_errors_are_mapped_without_leaking(
    client: TestClient,
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    exc: Exception,
    status: int,
    detail: str,
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise exc

    monkeypatch.setattr(harness.service, "ask", fail)
    monkeypatch.setattr(harness.service, "list_documents", fail)
    for response in (client.post("/ask", json={"question": "q"}), client.get("/documents")):
        assert response.status_code == status
        assert response.json() == {"detail": detail}
        assert "hunter2" not in response.text
        assert "10.0.0.5" not in response.text
    assert caplog.records
    assert all(record.levelname == "WARNING" for record in caplog.records)


def test_pdf_error_message_is_passed_through(
    client: TestClient, harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise PdfIngestionError("PDF contains no extractable text")

    monkeypatch.setattr(harness.service, "ingest_bytes", fail)
    response = client.post("/documents", files={"file": ("a.pdf", b"%PDF")})
    assert response.status_code == 400
    assert response.json() == {"detail": "PDF contains no extractable text"}


def test_invalid_document_id_is_422(client: TestClient) -> None:
    assert client.delete("/documents/not-a-uuid").status_code == 422


def test_cors_preflight(harness: Harness) -> None:
    app = create_app(harness.factory, cors_origins=["https://app.example"])
    with TestClient(app) as test_client:
        allowed = test_client.options(
            "/ask",
            headers={"Origin": "https://app.example", "Access-Control-Request-Method": "POST"},
        )
        assert allowed.status_code == 200
        assert allowed.headers["access-control-allow-origin"] == "https://app.example"
        denied = test_client.options(
            "/ask",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in denied.headers


def test_default_cors_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


@pytest.mark.usefixtures("isolated_env")
def test_default_factory_loads_settings(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Settings] = []

    @asynccontextmanager
    async def fake_context(settings: Settings) -> AsyncIterator[RagService]:
        seen.append(settings)
        yield harness.service

    monkeypatch.setenv("DATABASE_URL", "postgresql://from-env")
    monkeypatch.setattr(api, "create_service_context", fake_context)
    with TestClient(create_app()) as test_client:
        assert test_client.get("/documents").json() == []
    assert [s.database_url for s in seen] == ["postgresql://from-env"]


def test_module_level_app() -> None:
    assert isinstance(api.app, FastAPI)


def test_importing_package_does_not_import_web_or_config_modules() -> None:
    code = (
        "import sys, cited_rag\n"
        "loaded = {'fastapi', 'starlette', 'cited_rag.api', 'cited_rag.cli', 'cited_rag.config'}\n"
        "assert not loaded & set(sys.modules), loaded & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
