import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from cited_rag.errors import CitedRagError
from cited_rag.evals.dataset import (
    ensure_corpus_files,
    load_corpus,
    load_questions,
    validate_dataset,
)
from cited_rag.evals.models import CorpusEntry, EvalQuestion

pytestmark = pytest.mark.anyio

EVALS_DIR = Path(__file__).resolve().parents[2] / "evals"
PDF = b"%PDF-1.4 paper"
PDF_SHA256 = hashlib.sha256(PDF).hexdigest()


def _entry(filename: str = "dpr.pdf", **overrides: str) -> CorpusEntry:
    fields = {
        "filename": filename,
        "title": "A Paper",
        "authors": "A. Author",
        "venue": "EMNLP 2020",
        "license": "CC BY 4.0",
        "url": f"https://papers.example/{filename}",
        "sha256": PDF_SHA256,
    }
    return CorpusEntry.model_validate(fields | overrides)


def _question(question_id: str = "q1", expected_filename: str = "dpr.pdf") -> EvalQuestion:
    return EvalQuestion(
        id=question_id,
        question="What is k1?",
        query_type="lexical",
        answerable=True,
        expected_filename=expected_filename,
        expected_pages=[3],
    )


UNANSWERABLE = EvalQuestion(
    id="q9", question="Who won?", query_type="unanswerable", answerable=False
)


def _write_json(path: Path, content: Any) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _transport(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[httpx.MockTransport, list[str]]:
    """A mock transport and the list of URLs requested through it."""
    requested: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return handler(request)

    return httpx.MockTransport(record), requested


def _serve_pdf(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=PDF)


@pytest.mark.parametrize("filename", ["", ".", "..", "../up.pdf", "/abs.pdf", "sub\\dir.pdf"])
def test_corpus_entry_rejects_a_filename_that_is_a_path(filename: str) -> None:
    with pytest.raises(ValidationError, match="plain file name"):
        _entry(filename)


def test_load_corpus_and_questions(tmp_path: Path) -> None:
    corpus = [_entry("dpr.pdf"), _entry("alce.pdf")]
    questions = [_question("q1"), _question("q2", "alce.pdf"), UNANSWERABLE]
    corpus_path = _write_json(tmp_path / "corpus.json", [e.model_dump() for e in corpus])
    questions_path = _write_json(tmp_path / "questions.json", [q.model_dump() for q in questions])
    assert load_corpus(corpus_path) == corpus
    assert load_questions(questions_path) == questions
    validate_dataset(corpus, questions)


def test_load_questions_rejects_duplicate_ids(tmp_path: Path) -> None:
    questions = [_question(question_id) for question_id in ("q2", "q1", "q2")]
    path = _write_json(tmp_path / "questions.json", [q.model_dump() for q in questions])
    with pytest.raises(CitedRagError, match=r"^duplicate question IDs: q2$"):
        load_questions(path)


def test_load_missing_file_names_only_the_file(tmp_path: Path) -> None:
    with pytest.raises(CitedRagError, match=r"^cannot read missing\.json$"):
        load_corpus(tmp_path / "missing.json")


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("not json", r"^questions\.json is invalid at top level: Invalid JSON"),
        ('[{"id": "q1"}]', r"^questions\.json is invalid at 0\.question: Field required"),
    ],
)
def test_load_invalid_file_says_where(tmp_path: Path, content: str, match: str) -> None:
    path = tmp_path / "questions.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CitedRagError, match=match):
        load_questions(path)


def test_validate_dataset_rejects_unknown_filenames() -> None:
    questions = [_question("q1"), _question("q2", "new.pdf"), _question("q3", "gone.pdf")]
    with pytest.raises(CitedRagError, match=r"missing from the corpus: gone\.pdf, new\.pdf$"):
        validate_dataset([_entry("dpr.pdf")], [*questions, UNANSWERABLE])


def test_committed_dataset() -> None:
    corpus = load_corpus(EVALS_DIR / "corpus.json")
    questions = load_questions(EVALS_DIR / "questions.json")
    validate_dataset(corpus, questions)
    for entry in corpus:
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256)
        assert entry.license == "CC BY 4.0"
        assert entry.url.startswith("https://aclanthology.org/")
    assert Counter(question.expected_filename for question in questions) == {
        "dpr_2020.pdf": 5,
        "alce_2023.pdf": 5,
        "lost_in_the_middle_2024.pdf": 5,
        None: 3,
    }
    assert Counter(question.query_type for question in questions) == {
        "lexical": 7,
        "semantic": 8,
        "unanswerable": 3,
    }
    assert all(question.notes for question in questions)


async def test_ensure_corpus_files_downloads_and_verifies(tmp_path: Path) -> None:
    transport, requested = _transport(_serve_pdf)
    target = tmp_path / "data" / "evals"
    corpus = [_entry("dpr.pdf"), _entry("alce.pdf", sha256="")]
    paths = await ensure_corpus_files(corpus, target, transport=transport)
    assert paths == [target / "dpr.pdf", target / "alce.pdf"]
    assert requested == ["https://papers.example/dpr.pdf", "https://papers.example/alce.pdf"]
    # No temp file is left behind.
    assert {path: path.read_bytes() for path in target.iterdir()} == dict.fromkeys(paths, PDF)


async def test_ensure_corpus_files_downloads_only_missing_files(tmp_path: Path) -> None:
    (tmp_path / "dpr.pdf").write_bytes(PDF)
    transport, requested = _transport(_serve_pdf)
    corpus = [_entry("dpr.pdf"), _entry("alce.pdf")]
    paths = await ensure_corpus_files(corpus, tmp_path, transport=transport)
    assert paths == [tmp_path / "dpr.pdf", tmp_path / "alce.pdf"]
    assert requested == ["https://papers.example/alce.pdf"]


async def test_downloaded_checksum_mismatch_saves_nothing(tmp_path: Path) -> None:
    transport, _ = _transport(lambda request: httpx.Response(200, content=b"changed"))
    with pytest.raises(CitedRagError, match=r"^downloaded dpr\.pdf does not match its SHA-256$"):
        await ensure_corpus_files([_entry()], tmp_path, transport=transport)
    assert list(tmp_path.iterdir()) == []


async def test_cached_checksum_mismatch_keeps_the_file(tmp_path: Path) -> None:
    cached = tmp_path / "dpr.pdf"
    cached.write_bytes(b"edited")
    transport, requested = _transport(_serve_pdf)
    with pytest.raises(CitedRagError, match=r"^cached dpr\.pdf does not match its SHA-256$"):
        await ensure_corpus_files([_entry()], tmp_path, transport=transport)
    assert cached.read_bytes() == b"edited"
    assert requested == []


def _refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"cannot connect to {request.url}", request=request)


@pytest.mark.parametrize(
    ("handler", "url", "message"),
    [
        (
            lambda request: httpx.Response(404),
            "https://papers.example/dpr.pdf",
            "download of dpr.pdf failed with HTTP 404",
        ),
        (_refuse_connection, "https://papers.example/dpr.pdf", "download of dpr.pdf failed"),
        (_serve_pdf, "https://papers.example:port/dpr.pdf", "download of dpr.pdf failed"),
    ],
)
async def test_failed_download_does_not_leak_the_url(
    tmp_path: Path, handler: Callable[[httpx.Request], httpx.Response], url: str, message: str
) -> None:
    transport, _ = _transport(handler)
    with pytest.raises(CitedRagError) as caught:
        await ensure_corpus_files([_entry(url=url)], tmp_path, transport=transport)
    assert str(caught.value) == message
    assert caught.value.__suppress_context__  # tracebacks do not show the httpx error either
    assert list(tmp_path.iterdir()) == []


async def test_failed_write_leaves_no_temp_file_and_hides_the_path(tmp_path: Path) -> None:
    (tmp_path / "dpr.pdf").mkdir()  # a folder in the way makes the final rename fail
    transport, _ = _transport(_serve_pdf)
    with pytest.raises(CitedRagError) as caught:
        await ensure_corpus_files([_entry()], tmp_path, transport=transport)
    assert str(caught.value) == "cannot read or write dpr.pdf"
    assert [path.name for path in tmp_path.iterdir()] == ["dpr.pdf"]
