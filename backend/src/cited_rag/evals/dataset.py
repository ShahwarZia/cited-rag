"""Loading, validation and download of the benchmark dataset."""

import asyncio
import hashlib
import os
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import TypeAdapter, ValidationError

from cited_rag.errors import CitedRagError
from cited_rag.evals.models import CorpusEntry, EvalQuestion

_CORPUS = TypeAdapter(list[CorpusEntry])
_QUESTIONS = TypeAdapter(list[EvalQuestion])
_TIMEOUT_SECONDS = 30.0


def _load[T](adapter: TypeAdapter[T], path: Path) -> T:
    try:
        return adapter.validate_json(path.read_bytes())
    except OSError:
        raise CitedRagError(f"cannot read {path.name}") from None
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(part) for part in error["loc"]) or "top level"
        raise CitedRagError(f"{path.name} is invalid at {location}: {error['msg']}") from None


def load_corpus(path: Path) -> list[CorpusEntry]:
    """Load the corpus manifest."""
    return _load(_CORPUS, path)


def load_questions(path: Path) -> list[EvalQuestion]:
    """Load the labeled questions; their IDs must be unique."""
    questions = _load(_QUESTIONS, path)
    counts = Counter(question.id for question in questions)
    duplicates = [question_id for question_id, count in counts.items() if count > 1]
    if duplicates:
        raise CitedRagError(f"duplicate question IDs: {', '.join(duplicates)}")
    return questions


def validate_dataset(corpus: Sequence[CorpusEntry], questions: Sequence[EvalQuestion]) -> None:
    """Raise ``CitedRagError`` when a question expects a file that is not in the corpus."""
    expected = {q.expected_filename for q in questions if q.expected_filename is not None}
    unknown = sorted(expected - {entry.filename for entry in corpus})
    if unknown:
        raise CitedRagError(f"questions expect files missing from the corpus: {', '.join(unknown)}")


def _verify_sha256(
    entry: CorpusEntry, data: bytes, *, source: Literal["cached", "downloaded"]
) -> None:
    if entry.sha256 and hashlib.sha256(data).hexdigest() != entry.sha256:
        raise CitedRagError(f"{source} {entry.filename} does not match its SHA-256")


async def _download(client: httpx.AsyncClient, entry: CorpusEntry) -> bytes:
    try:
        response = await client.get(entry.url)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise CitedRagError(f"download of {entry.filename} failed with HTTP {status}") from None
    except httpx.HTTPError, httpx.InvalidURL:
        raise CitedRagError(f"download of {entry.filename} failed") from None
    return response.content


def _write_atomically(path: Path, data: bytes) -> None:
    """Write a temp file in the same folder, then ``os.replace``."""
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    except OSError:
        with suppress(OSError):
            temp.unlink(missing_ok=True)
        raise


async def ensure_corpus_files(
    corpus: Sequence[CorpusEntry],
    target_dir: Path,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[Path]:
    """Download the missing PDFs into ``target_dir`` and return every path in corpus order.

    Cached files are checked against their SHA-256 too and are never overwritten. Raises
    ``CitedRagError``, whose message names the file but never its URL or local path.
    """
    paths = [target_dir / entry.filename for entry in corpus]
    async with httpx.AsyncClient(
        transport=transport, timeout=_TIMEOUT_SECONDS, follow_redirects=True
    ) as client:
        for entry, path in zip(corpus, paths, strict=True):
            try:
                if path.is_file():
                    cached = await asyncio.to_thread(path.read_bytes)
                    _verify_sha256(entry, cached, source="cached")
                else:
                    data = await _download(client, entry)
                    _verify_sha256(entry, data, source="downloaded")
                    await asyncio.to_thread(_write_atomically, path, data)
            except OSError:
                raise CitedRagError(f"cannot read or write {entry.filename}") from None
    return paths
