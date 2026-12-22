import hashlib
import json
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import FakeChatModel, FakeEmbedder, FakeStore, Harness, answer_json, make_result
from pdf_builder import build_pdf
from pydantic import ValidationError

from cited_rag.config import Settings
from cited_rag.errors import CitedRagError, ProviderError, StoreError
from cited_rag.evals import runner
from cited_rag.evals.metrics import format_markdown_tables
from cited_rag.evals.models import CorpusEntry, EvalQuestion, EvalReport
from cited_rag.evals.runner import build_parser, run_eval, run_eval_cli
from cited_rag.models import ParsedDocument, TextChunk
from cited_rag.providers.base import ChatMessage, ChatResponse
from cited_rag.rag.service import RagService
from cited_rag.store.base import StoredDocument

pytestmark = pytest.mark.anyio

PDFS = {
    "dpr.pdf": build_pdf(["Dense retrieval", "BM25 uses k1 = 0.9"]),
    "alce.pdf": build_pdf(["Citations"]),
}
CORPUS = [
    CorpusEntry(
        filename=filename,
        title="A Paper",
        authors="A. Author",
        venue="EMNLP",
        license="CC BY 4.0",
        url=f"https://papers.example/{filename}",
        sha256=hashlib.sha256(data).hexdigest(),
    )
    for filename, data in PDFS.items()
]
QUESTIONS = [
    EvalQuestion(
        id="dpr-1",
        question="What is k1?",
        query_type="lexical",
        answerable=True,
        expected_filename="dpr.pdf",
        expected_pages=[2],
    ),
    EvalQuestion(id="none-1", question="Who won?", query_type="unanswerable", answerable=False),
]


class FailsOnFirstCall(FakeChatModel):
    """A chat model whose first call raises, like a timeout."""

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        response = await super().generate(messages, response_schema=response_schema)
        if len(self.calls) == 1:
            raise ProviderError("request timed out")
        return response


class RenamingStore(FakeStore):
    """A store that already knows every PDF under another name."""

    async def save_document(
        self,
        doc: ParsedDocument,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> StoredDocument:
        stored = await super().save_document(doc, chunks, embeddings)
        return stored.model_copy(update={"filename": "uploaded.pdf"})


@pytest.fixture
def pdf_paths(tmp_path: Path) -> dict[str, Path]:
    paths = {filename: tmp_path / filename for filename in PDFS}
    for filename, path in paths.items():
        path.write_bytes(PDFS[filename])
    return paths


@pytest.fixture
def harness() -> Harness:
    """A service that always finds the k1 page second and answers from it."""
    harness = Harness()
    harness.store.results = [
        make_result("Citations", filename="alce.pdf", page_number=1),
        make_result("BM25 uses k1 = 0.9", filename="dpr.pdf", page_number=2),
    ]
    harness.chat.content = answer_json(True, "0.9 [S2]", [("S2", "k1 = 0.9")])
    return harness


@pytest.fixture
def cli_args(tmp_path: Path) -> list[str]:
    """Arguments that keep every path of a CLI run inside ``tmp_path``."""
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([entry.model_dump() for entry in CORPUS]), encoding="utf-8")
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([q.model_dump() for q in QUESTIONS]), encoding="utf-8")
    return [
        f"--corpus={corpus}",
        f"--questions={questions}",
        f"--pdf-dir={tmp_path / 'pdfs'}",
        f"--output={tmp_path / 'out' / 'results.json'}",
    ]


def _serve_pdfs(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=PDFS[request.url.path.removeprefix("/")])


TRANSPORT = httpx.MockTransport(_serve_pdfs)


async def test_run_eval_searches_only_the_corpus(
    harness: Harness, pdf_paths: dict[str, Path]
) -> None:
    unrelated = await harness.service.ingest_bytes(build_pdf(["Private"]), filename="private.pdf")
    await run_eval(
        service=harness.service,
        corpus=CORPUS,
        pdf_paths=pdf_paths,
        questions=QUESTIONS,
        top_k=2,
        rrf_k=10,
    )
    corpus_ids = [
        document.id
        for document in harness.store.documents.values()
        if document.id != unrelated.document.id
    ]
    assert [harness.store.documents[id_].filename for id_ in corpus_ids] == ["dpr.pdf", "alce.pdf"]
    searches = harness.store.searches
    assert all(search["document_ids"] == corpus_ids for search in searches)
    assert all((search["top_k"], search["rrf_k"]) == (2, 10) for search in searches)
    # Retrieval in three modes, then Q&A in two, each over both questions.
    assert [search["mode"] for search in searches] == [
        *["vector", "vector", "keyword", "keyword", "hybrid", "hybrid"],
        *["vector", "vector", "hybrid", "hybrid"],
    ]
    assert [search["query_text"] for search in searches] == ["What is k1?", "Who won?"] * 5
    assert all(
        (search["query_embedding"] is None) == (search["mode"] == "keyword") for search in searches
    )


async def test_run_eval_report(harness: Harness, pdf_paths: dict[str, Path]) -> None:
    report = await run_eval(
        service=harness.service,
        corpus=CORPUS,
        pdf_paths=pdf_paths,
        questions=QUESTIONS,
        embed_model="embed",
        chat_model_name="chat",
    )
    assert (report.top_k, report.rrf_k) == (5, 60)
    assert (report.embed_model, report.chat_model) == ("embed", "chat")

    assert [summary.mode for summary in report.retrieval] == ["vector", "keyword", "hybrid"]
    assert [(s.recall_at_k, s.mrr_at_k) for s in report.retrieval] == [(1.0, 0.5)] * 3
    assert len(report.retrieval_cases) == 6
    assert report.retrieval_cases[0].top_hits == [("alce.pdf", 1), ("dpr.pdf", 2)]
    assert all(case.latency_ms >= 0 for case in report.retrieval_cases)

    assert [summary.mode for summary in report.qa] == ["vector", "hybrid"]
    for summary in report.qa:
        assert summary.citation_page_accuracy == 1.0
        assert summary.quote_verification_rate == 1.0
        assert summary.refusal_accuracy == 0.0  # the fake model answers everything
        assert summary.failed_count == 0
    assert [case.question_id for case in report.qa_cases] == ["dpr-1", "none-1"] * 2


async def test_run_eval_records_a_failed_ask_and_continues(
    harness: Harness, pdf_paths: dict[str, Path], caplog: pytest.LogCaptureFixture
) -> None:
    chat = FailsOnFirstCall(harness.chat.content)
    report = await run_eval(
        service=RagService(harness.store, FakeEmbedder(), chat),
        corpus=CORPUS,
        pdf_paths=pdf_paths,
        questions=QUESTIONS,
    )
    assert len(chat.calls) == 4
    assert [case.failed for case in report.qa_cases] == [True, False, False, False]
    assert [summary.failed_count for summary in report.qa] == [1, 0]
    assert [summary.citation_page_accuracy for summary in report.qa] == [0.0, 1.0]
    assert caplog.messages == ["dpr-1 failed in vector mode: request timed out"]


async def test_run_eval_rejects_a_paper_stored_under_another_name(
    pdf_paths: dict[str, Path],
) -> None:
    store = RenamingStore()
    with pytest.raises(CitedRagError, match=r"^dpr\.pdf is already stored as uploaded\.pdf; "):
        await run_eval(
            service=RagService(store, FakeEmbedder(), FakeChatModel()),
            corpus=CORPUS,
            pdf_paths=pdf_paths,
            questions=QUESTIONS,
        )
    assert store.searches == []


def test_parser_defaults() -> None:
    assert vars(build_parser().parse_args([])) == {
        "corpus": Path("../evals/corpus.json"),
        "questions": Path("../evals/questions.json"),
        "pdf_dir": Path("../data/evals"),
        "output": Path("../evals/results.json"),
        "retrieval_modes": ["vector", "keyword", "hybrid"],
        "qa_modes": ["vector", "hybrid"],
        "top_k": 5,
        "rrf_k": 60,
    }


def test_parser_modes_keep_their_order_without_repeats() -> None:
    args = build_parser().parse_args(["--retrieval-modes=hybrid, vector,hybrid", "--qa-modes=none"])
    assert args.retrieval_modes == ["hybrid", "vector"]
    assert args.qa_modes == []


@pytest.mark.parametrize(
    ("argument", "message"),
    [
        ("--retrieval-modes=vector,fuzzy", "unknown mode 'fuzzy', choose from"),
        ("--retrieval-modes=none", "unknown mode 'none', choose from"),
        ("--qa-modes=", "unknown mode '', choose from"),
        ("--top-k=0", "must be positive"),
        ("--rrf-k=x", "invalid"),
    ],
)
async def test_cli_rejects_bad_arguments(
    harness: Harness, capsys: pytest.CaptureFixture[str], argument: str, message: str
) -> None:
    with pytest.raises(SystemExit) as caught:
        await run_eval_cli([argument], service_factory=harness.factory)
    assert caught.value.code == 2
    assert message in capsys.readouterr().err
    assert harness.opened == 0


async def test_cli_prints_tables_and_writes_the_report(
    harness: Harness, cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = await run_eval_cli(cli_args, service_factory=harness.factory, transport=TRANSPORT)
    output = capsys.readouterr()
    assert (exit_code, output.err) == (0, "")
    report = EvalReport.model_validate_json((tmp_path / "out" / "results.json").read_bytes())
    assert output.out == f"{format_markdown_tables(report)}\n"
    assert "### Grounded Q&A" in output.out
    assert [summary.mode for summary in report.qa] == ["vector", "hybrid"]
    assert {path.name for path in (tmp_path / "pdfs").iterdir()} == {"dpr.pdf", "alce.pdf"}
    assert (harness.opened, harness.closed) == (1, 1)


async def test_cli_retrieval_only(
    harness: Harness, cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = await run_eval_cli(
        [*cli_args, "--qa-modes=none", "--retrieval-modes=keyword", "--top-k=1", "--rrf-k=20"],
        service_factory=harness.factory,
        transport=TRANSPORT,
    )
    assert exit_code == 0
    assert harness.chat.calls == []
    report = EvalReport.model_validate_json((tmp_path / "out" / "results.json").read_bytes())
    assert (report.qa, report.qa_cases) == ([], [])
    assert [(s.mode, s.recall_at_k) for s in report.retrieval] == [("keyword", 0.0)]
    assert (report.top_k, report.rrf_k) == (1, 20)
    assert "Grounded Q&A" not in capsys.readouterr().out


async def test_cli_uses_the_configured_service_and_model_names(
    harness: Harness, cli_args: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        database_url="postgresql://unused", ollama_embed_model="embed", ollama_chat_model="chat"
    )

    def create_service_context(received: Settings) -> AbstractAsyncContextManager[RagService]:
        assert received is settings
        return harness.factory()

    monkeypatch.setattr(runner, "load_settings", lambda: settings)
    monkeypatch.setattr(runner, "create_service_context", create_service_context)
    assert await run_eval_cli(cli_args, transport=TRANSPORT) == 0
    report = EvalReport.model_validate_json((tmp_path / "out" / "results.json").read_bytes())
    assert (report.embed_model, report.chat_model) == ("embed", "chat")


async def test_cli_invalid_configuration_names_only_the_fields(
    cli_args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def load_settings() -> Settings:
        raise ValidationError.from_exception_data(
            "Settings", [{"type": "missing", "loc": ("database_url",), "input": "secret"}]
        )

    monkeypatch.setattr(runner, "load_settings", load_settings)
    assert await run_eval_cli(cli_args, transport=TRANSPORT) == 1
    assert capsys.readouterr().err == "error: invalid configuration: database_url\n"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ProviderError("details"), "model provider error"),
        (StoreError("details"), "storage service error"),
        (CitedRagError("what went wrong"), "what went wrong"),
        (ValueError("bad value"), "bad value"),
    ],
)
async def test_cli_maps_errors_during_the_run(
    harness: Harness,
    cli_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    async def search(**kwargs: Any) -> list[Any]:
        raise error

    monkeypatch.setattr(harness.store, "search", search)
    exit_code = await run_eval_cli(cli_args, service_factory=harness.factory, transport=TRANSPORT)
    output = capsys.readouterr()
    assert (exit_code, output.out, output.err) == (1, "", f"error: {message}\n")
    assert not (tmp_path / "out" / "results.json").exists()


async def test_cli_rejects_an_invalid_dataset_before_opening_the_service(
    harness: Harness, cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "corpus.json").write_text("[]", encoding="utf-8")
    assert await run_eval_cli(cli_args, service_factory=harness.factory) == 1
    assert "missing from the corpus: dpr.pdf" in capsys.readouterr().err
    assert harness.opened == 0


async def test_cli_checks_the_output_folder_before_the_run(
    harness: Harness, cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "out").write_text("a file where the folder should go", encoding="utf-8")
    exit_code = await run_eval_cli(cli_args, service_factory=harness.factory, transport=TRANSPORT)
    assert exit_code == 1
    assert capsys.readouterr().err == "error: cannot write results.json\n"
    assert harness.opened == 0


async def test_cli_still_prints_the_tables_when_the_report_cannot_be_written(
    harness: Harness, cli_args: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "out" / "results.json").mkdir(parents=True)
    exit_code = await run_eval_cli(cli_args, service_factory=harness.factory, transport=TRANSPORT)
    output = capsys.readouterr()
    assert (exit_code, output.err) == (1, "error: cannot write results.json\n")
    assert output.out.startswith("### Retrieval")


def test_main_exits_with_the_cli_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[Sequence[str]] = []

    async def run_cli(argv: Sequence[str]) -> int:
        received.append(argv)
        return 3

    monkeypatch.setattr(runner, "run_eval_cli", run_cli)
    monkeypatch.setattr("sys.argv", ["cited-rag-eval", "--top-k=3"])
    with pytest.raises(SystemExit) as caught:
        runner.main()
    assert caught.value.code == 3
    assert received == [["--top-k=3"]]
