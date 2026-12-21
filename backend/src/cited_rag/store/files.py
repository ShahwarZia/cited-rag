"""Storage-neutral contract and local-disk implementation for raw PDF bytes."""

import asyncio
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

from cited_rag.errors import StoreError


class FileStore(Protocol):
    """Persistence of the original PDF bytes, keyed by document id."""

    async def save(self, document_id: UUID, data: bytes) -> None:
        """Store the bytes for a document, replacing any existing file."""
        ...

    async def load(self, document_id: UUID) -> bytes | None:
        """Return the stored bytes, or None if there is no file for the document."""
        ...

    async def delete(self, document_id: UUID) -> bool:
        """Delete the stored file; return whether it existed."""
        ...


@contextmanager
def _file_errors() -> Iterator[None]:
    """Map ``OSError`` to a StoreError that never exposes local paths."""
    try:
        yield
    except OSError:
        raise StoreError("File storage operation failed") from None


class LocalFileStore:
    """FileStore that keeps ``{document_id}.pdf`` files in one local directory."""

    def __init__(self, root: Path) -> None:
        if not str(root).strip():
            raise StoreError("File storage root must not be empty")
        self._root = root

    def _path(self, document_id: UUID) -> Path:
        return self._root / f"{document_id}.pdf"

    async def save(self, document_id: UUID, data: bytes) -> None:
        """Write atomically: a temp file in the same directory, then ``os.replace``."""
        target = self._path(document_id)
        temp = self._root / f".{document_id}.{uuid4().hex}.tmp"

        def write() -> None:
            self._root.mkdir(parents=True, exist_ok=True)
            try:
                temp.write_bytes(data)
                os.replace(temp, target)
            except OSError:
                with suppress(OSError):
                    temp.unlink(missing_ok=True)
                raise

        with _file_errors():
            await asyncio.to_thread(write)

    async def load(self, document_id: UUID) -> bytes | None:
        """Return the file's bytes, or None if it does not exist."""
        return await self._run_missing_ok(self._path(document_id).read_bytes, None)

    async def delete(self, document_id: UUID) -> bool:
        """Delete the file; return whether it existed."""
        target = self._path(document_id)

        def unlink() -> bool:
            target.unlink()
            return True

        return await self._run_missing_ok(unlink, False)

    @staticmethod
    async def _run_missing_ok[T, D](operation: Callable[[], T], default: D) -> T | D:
        def run() -> T | D:
            try:
                return operation()
            except FileNotFoundError:
                return default

        with _file_errors():
            return await asyncio.to_thread(run)
