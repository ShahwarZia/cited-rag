"""Thin FastAPI HTTP layer over RagService."""

import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import PureWindowsPath
from typing import Annotated, cast
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cited_rag import __version__
from cited_rag.config import ApiSettings, ServiceFactory, create_service_context, load_settings
from cited_rag.errors import PdfIngestionError, ProviderError, StoreError
from cited_rag.models import SourceType
from cited_rag.pdf import DEFAULT_MAX_BYTES
from cited_rag.rag.models import AskResponse, IngestResult
from cited_rag.rag.service import RagService
from cited_rag.store.base import SearchMode, StoredDocument

__all__ = ["AskRequest", "ServiceFactory", "app", "create_app"]

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = ("http://localhost:3000",)
_FALLBACK_FILENAME = "upload.pdf"
_FALLBACK_DOWNLOAD_NAME = "document.pdf"


class AskRequest(BaseModel):
    """Body of ``POST /ask``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1)
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    document_ids: list[UUID] | None = None
    source_types: list[SourceType] | None = None
    rrf_k: int = Field(default=60, ge=1)


def _inline_disposition(filename: str) -> str:
    """Build a Content-Disposition value from a filename that is safe to place in a header.

    Control characters, quotes, backslashes and non-ASCII characters are dropped, so the value
    can neither break out of the quoted string nor inject headers.
    """
    safe = "".join(
        char for char in filename if char.isascii() and char.isprintable() and char not in '"\\'
    ).strip()
    return f'inline; filename="{safe or _FALLBACK_DOWNLOAD_NAME}"'


def _get_service(request: Request) -> RagService:
    return cast(RagService, request.app.state.rag_service)


ServiceDep = Annotated[RagService, Depends(_get_service)]

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/documents", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile, service: ServiceDep) -> IngestResult:
    data = await file.read(DEFAULT_MAX_BYTES + 1)
    if len(data) > DEFAULT_MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"PDF file exceeds the {DEFAULT_MAX_BYTES} byte limit",
        )
    # Keep only the base name; browsers on Windows may send a full path.
    filename = PureWindowsPath(file.filename or "").name or _FALLBACK_FILENAME
    return await service.ingest_bytes(data, filename=filename)


@router.get("/documents")
async def list_documents(service: ServiceDep) -> list[StoredDocument]:
    return await service.list_documents()


@router.get("/documents/{document_id}/file")
async def get_document_file(document_id: UUID, service: ServiceDep) -> Response:
    found = await service.get_document_file(document_id)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document file not found")
    document, data = found
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": _inline_disposition(document.filename),
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: UUID, service: ServiceDep) -> Response:
    if not await service.delete_document(document_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/ask")
async def ask(body: AskRequest, service: ServiceDep) -> AskResponse:
    return await service.ask(
        body.question,
        mode=body.mode,
        top_k=body.top_k,
        document_ids=body.document_ids,
        source_types=body.source_types,
        rrf_k=body.rrf_k,
    )


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


async def _pdf_error(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("PDF ingestion failed", exc_info=exc)
    return _error(status.HTTP_400_BAD_REQUEST, str(exc))


async def _value_error(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("Invalid request", exc_info=exc)
    # A pydantic ValidationError message echoes input values, so only plain messages are shown.
    detail = "Invalid request" if isinstance(exc, ValidationError) else str(exc)
    return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, detail)


async def _provider_error(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("Model provider error", exc_info=exc)
    return _error(status.HTTP_502_BAD_GATEWAY, "Model provider error")


async def _store_error(_: Request, exc: Exception) -> JSONResponse:
    logger.warning("Storage service error", exc_info=exc)
    return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "Storage service error")


def _default_service_factory() -> AbstractAsyncContextManager[RagService]:
    return create_service_context(load_settings())


def create_app(
    service_factory: ServiceFactory | None = None,
    *,
    cors_origins: Sequence[str] = DEFAULT_CORS_ORIGINS,
) -> FastAPI:
    """Build the app. The service is opened at startup and closed at shutdown."""
    factory = service_factory or _default_service_factory

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with factory() as service:
            app.state.rag_service = service
            yield

    app = FastAPI(title="cited-rag", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.add_exception_handler(PdfIngestionError, _pdf_error)
    app.add_exception_handler(ValueError, _value_error)
    app.add_exception_handler(ProviderError, _provider_error)
    app.add_exception_handler(StoreError, _store_error)
    return app


app = create_app(cors_origins=ApiSettings().cors_origins)
