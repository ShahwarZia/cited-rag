import json
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fakes import Harness, answer_json, make_result
from pdf_builder import build_pdf

from cited_rag import cli
from cited_rag.cli import run_cli
from cited_rag.config import ServiceFactory, Settings
from cited_rag.errors import PdfIngestionError, ProviderError, StoreError
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.rag.service import RagService

pytestmark = pytest.mark.anyio

SECRET = "postgresql://user:hunter2@db.internal:5432/x http://10.0.0.5:11434"


@pytest.fixture
def harness() -> Harness:
    return Harness()


async def _run(harness: Harness, *argv: str) -> int:
    return await run_cli(list(argv), service_factory=harness.factory)


async def test_ingest_list_delete(
    harness: Harness, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "paper.pdf"
    path.write_bytes(build_pdf(["Some paper text"]))
    assert await _run(harness, "ingest", str(path)) == 0
    [document] = harness.store.documents.values()
    assert capsys.readouterr().out == f"Ingested paper.pdf (1 chunks)\nid: {document.id}\n"
    assert harness.closed == 1

    assert await _run(harness, "list") == 0
    assert capsys.readouterr().out == f"{document.id}  paper.pdf  1 pages  2026-01-01 00:00\n"

    assert await _run(harness, "delete", str(document.id)) == 0
    assert capsys.readouterr().out == f"Deleted {document.id}\n"

    assert await _run(harness, "list") == 0
    assert capsys.readouterr().out == "No documents.\n"


async def test_delete_not_found(harness: Harness, capsys: pytest.CaptureFixture[str]) -> None:
    missing = uuid4()
    assert await _run(harness, "delete", str(missing)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: document not found: {missing}\n"


async def test_ingest_missing_file(
    harness: Harness, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(harness, "ingest", str(tmp_path / "nope.pdf")) == 1
    assert capsys.readouterr().err == "error: PDF file not found: nope.pdf\n"


async def test_ask_human_output(harness: Harness, capsys: pytest.CaptureFixture[str]) -> None:
    harness.store.results = [
        make_result("Cats sleep a lot.", filename="cats.pdf", page_number=3),
        make_result("Notes on dogs.", filename=None, page_number=None),
    ]
    harness.chat.content = answer_json(
        True, "Cats sleep a lot.", [("S1", "Cats sleep"), ("S2", "dogs bark")]
    )
    assert await _run(harness, "ask", "Do cats sleep?", "--mode", "keyword", "--top-k", "2") == 0
    assert capsys.readouterr().out == (
        "Cats sleep a lot.\n"
        "\n"
        "Sources:\n"
        '  [1] [cats.pdf, p. 3] "Cats sleep"\n'
        '  [2] [pdf] "dogs bark" (unverified)\n'
    )
    search = harness.store.searches[0]
    assert (search["mode"], search["top_k"]) == ("keyword", 2)


async def test_ask_refusal_prints_not_found(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(harness, "ask", "Anything?") == 0
    assert capsys.readouterr().out == f"{NOT_FOUND_ANSWER}\n"
    assert harness.store.searches[0]["mode"] == "hybrid"
    assert harness.store.searches[0]["top_k"] == 5


async def test_ask_json(harness: Harness, capsys: pytest.CaptureFixture[str]) -> None:
    harness.store.results = [make_result("The answer is 42.")]
    harness.chat.content = answer_json(True, "42", [("S1", "answer is 42")])
    assert await _run(harness, "ask", "What is it?", "--json") == 0
    body = json.loads(capsys.readouterr().out)
    assert body["grounded"] is True
    assert body["answer"] == "42"
    assert body["citations"][0]["quote_verified"] is True


async def test_ask_blank_question_is_error(
    harness: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    assert await _run(harness, "ask", "  ") == 1
    assert capsys.readouterr().err == "error: question must not be blank\n"


@pytest.mark.parametrize(
    ("exc", "message"),
    [
        (ProviderError(f"boom {SECRET}"), "model provider error"),
        (StoreError(f"boom {SECRET}"), "storage service error"),
        (PdfIngestionError("PDF has no pages"), "PDF has no pages"),
    ],
)
async def test_errors_go_to_stderr_without_leaking(
    harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    exc: Exception,
    message: str,
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        raise exc

    monkeypatch.setattr(harness.service, "list_documents", fail)
    assert await _run(harness, "list") == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"error: {message}\n"
    assert harness.closed == 0


async def test_validation_error_does_not_echo_input(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fail(*args: Any, **kwargs: Any) -> None:
        Settings(database_url=SECRET, ollama_num_ctx=SECRET)  # type: ignore[arg-type]

    monkeypatch.setattr(harness.service, "list_documents", fail)
    assert await _run(harness, "list") == 1
    assert capsys.readouterr().err == "error: invalid input\n"


async def test_factory_errors_are_handled(capsys: pytest.CaptureFixture[str]) -> None:
    @asynccontextmanager
    async def broken() -> AsyncIterator[RagService]:
        raise StoreError(f"cannot connect {SECRET}")
        yield

    assert await run_cli(["list"], service_factory=broken) == 1
    assert capsys.readouterr().err == "error: storage service error\n"


@pytest.mark.parametrize(
    "argv",
    [[], ["delete", "not-a-uuid"], ["ask", "q", "--mode", "fuzzy"], ["ask", "q", "--top-k", "x"]],
)
async def test_argument_errors_exit_2(harness: Harness, argv: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        await _run(harness, *argv)
    assert info.value.code == 2
    assert harness.opened == 0


@pytest.mark.usefixtures("isolated_env")
async def test_missing_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", SECRET)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "not-an-int")
    assert await run_cli(["list"]) == 1
    err = capsys.readouterr().err
    assert err == "error: invalid configuration: database_url, ollama_num_ctx\n"


@pytest.mark.usefixtures("isolated_env")
async def test_default_factory_uses_settings(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Settings] = []

    @asynccontextmanager
    async def fake_context(settings: Settings) -> AsyncIterator[RagService]:
        seen.append(settings)
        yield harness.service

    monkeypatch.setenv("DATABASE_URL", "postgresql://from-env")
    monkeypatch.setattr(cli, "create_service_context", fake_context)
    assert await run_cli(["list"]) == 0
    assert capsys.readouterr().out == "No documents.\n"
    assert [s.database_url for s in seen] == ["postgresql://from-env"]


def test_main_runs_cli_with_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], ServiceFactory | None]] = []

    async def fake_run_cli(
        argv: Sequence[str], *, service_factory: ServiceFactory | None = None
    ) -> int:
        calls.append((list(argv), service_factory))
        return 3

    monkeypatch.setattr(cli, "run_cli", fake_run_cli)
    monkeypatch.setattr(sys, "argv", ["cited-rag", "list"])
    with pytest.raises(SystemExit) as info:
        cli.main()
    assert info.value.code == 3
    assert calls == [(["list"], None)]
