"""Benchmark runner and its command-line interface."""

import argparse
import asyncio
import logging
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import get_args
from uuid import UUID

import httpx
from pydantic import ValidationError

from cited_rag.config import ServiceFactory, create_service_context, load_settings
from cited_rag.errors import CitedRagError, ProviderError, StoreError
from cited_rag.evals.dataset import (
    ensure_corpus_files,
    load_corpus,
    load_questions,
    validate_dataset,
)
from cited_rag.evals.metrics import (
    failed_qa_case,
    format_markdown_tables,
    score_qa_case,
    score_retrieval_case,
    summarize_qa,
    summarize_retrieval,
)
from cited_rag.evals.models import (
    CorpusEntry,
    EvalQuestion,
    EvalReport,
    QaCaseResult,
    RetrievalCaseResult,
)
from cited_rag.rag.service import RagService
from cited_rag.store.base import SearchMode

logger = logging.getLogger(__name__)


async def _ingest_corpus(
    service: RagService, corpus: Sequence[CorpusEntry], pdf_paths: Mapping[str, Path]
) -> list[UUID]:
    document_ids: list[UUID] = []
    for entry in corpus:
        document = (await service.ingest_file(pdf_paths[entry.filename])).document
        if document.filename != entry.filename:
            # A known PDF keeps the name of its first upload, so every hit would score as a miss.
            raise CitedRagError(
                f"{entry.filename} is already stored as {document.filename}; "
                "delete that document and run again"
            )
        document_ids.append(document.id)
    return document_ids


async def _retrieve_case(
    service: RagService,
    question: EvalQuestion,
    mode: SearchMode,
    document_ids: Sequence[UUID],
    *,
    top_k: int,
    rrf_k: int,
) -> RetrievalCaseResult:
    start = perf_counter()
    results = await service.retrieve(
        question.question, mode=mode, top_k=top_k, document_ids=document_ids, rrf_k=rrf_k
    )
    latency_ms = (perf_counter() - start) * 1000
    return score_retrieval_case(question, mode, results, latency_ms=latency_ms)


async def _ask_case(
    service: RagService,
    question: EvalQuestion,
    mode: SearchMode,
    document_ids: Sequence[UUID],
    *,
    top_k: int,
    rrf_k: int,
) -> QaCaseResult:
    start = perf_counter()
    try:
        response = await service.ask(
            question.question, mode=mode, top_k=top_k, document_ids=document_ids, rrf_k=rrf_k
        )
    except CitedRagError as exc:
        latency_s = perf_counter() - start
        logger.warning("%s failed in %s mode: %s", question.id, mode, exc)
        return failed_qa_case(question, mode, latency_s=latency_s)
    return score_qa_case(question, response, latency_s=perf_counter() - start)


async def run_eval(
    *,
    service: RagService,
    corpus: Sequence[CorpusEntry],
    pdf_paths: Mapping[str, Path],
    questions: Sequence[EvalQuestion],
    retrieval_modes: Sequence[SearchMode] = ("vector", "keyword", "hybrid"),
    qa_modes: Sequence[SearchMode] = ("vector", "hybrid"),
    top_k: int = 5,
    rrf_k: int = 60,
    embed_model: str = "",
    chat_model_name: str = "",
) -> EvalReport:
    """Ingest the corpus, then score every question in every mode on those documents only.

    ``pdf_paths`` maps each corpus filename to its PDF. An error while ingesting or retrieving
    ends the run; an error while asking is recorded as a failed case and the run continues.
    """
    document_ids = await _ingest_corpus(service, corpus, pdf_paths)
    retrieval_cases = [
        await _retrieve_case(service, question, mode, document_ids, top_k=top_k, rrf_k=rrf_k)
        for mode in retrieval_modes
        for question in questions
    ]
    qa_cases = [
        await _ask_case(service, question, mode, document_ids, top_k=top_k, rrf_k=rrf_k)
        for mode in qa_modes
        for question in questions
    ]
    return EvalReport(
        top_k=top_k,
        rrf_k=rrf_k,
        embed_model=embed_model,
        chat_model=chat_model_name,
        retrieval=[summarize_retrieval(mode, retrieval_cases) for mode in retrieval_modes],
        qa=[summarize_qa(mode, qa_cases) for mode in qa_modes],
        retrieval_cases=retrieval_cases,
        qa_cases=qa_cases,
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _search_modes(value: str) -> list[SearchMode]:
    """Parse comma-separated search modes, keeping their order and dropping repeats."""
    known: dict[str, SearchMode] = {mode: mode for mode in get_args(SearchMode)}
    try:
        return list(dict.fromkeys(known[name.strip()] for name in value.split(",")))
    except KeyError as exc:
        raise argparse.ArgumentTypeError(
            f"unknown mode {exc}, choose from {', '.join(known)}"
        ) from None


def _qa_modes(value: str) -> list[SearchMode]:
    """Parse search modes, or ``none`` for an empty list."""
    return [] if value == "none" else _search_modes(value)


def build_parser() -> argparse.ArgumentParser:
    """Build the ``cited-rag-eval`` argument parser. Its default paths assume ``backend/``."""
    parser = argparse.ArgumentParser(
        prog="cited-rag-eval",
        description="Measure retrieval and citation quality on the benchmark dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("../evals/corpus.json"), help="corpus manifest"
    )
    parser.add_argument(
        "--questions", type=Path, default=Path("../evals/questions.json"), help="labeled questions"
    )
    parser.add_argument(
        "--pdf-dir", type=Path, default=Path("../data/evals"), help="folder for the corpus PDFs"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("../evals/results.json"), help="JSON report to write"
    )
    parser.add_argument(
        "--retrieval-modes",
        type=_search_modes,
        default="vector,keyword,hybrid",
        help="search modes to compare on retrieval",
    )
    parser.add_argument(
        "--qa-modes",
        type=_qa_modes,
        default="vector,hybrid",
        help="search modes to compare on grounded Q&A, or none to skip it",
    )
    parser.add_argument("--top-k", type=_positive_int, default=5, help="chunks per search")
    parser.add_argument(
        "--rrf-k", type=_positive_int, default=60, help="RRF constant for hybrid search"
    )
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


@contextmanager
def _output_errors(path: Path) -> Iterator[None]:
    """Map ``OSError`` to a CitedRagError that names only the output file."""
    try:
        yield
    except OSError:
        raise CitedRagError(f"cannot write {path.name}") from None


async def _run_from_args(
    args: argparse.Namespace,
    service_factory: ServiceFactory,
    transport: httpx.AsyncBaseTransport | None,
    *,
    embed_model: str,
    chat_model_name: str,
) -> EvalReport:
    corpus = load_corpus(args.corpus)
    questions = load_questions(args.questions)
    validate_dataset(corpus, questions)
    paths = await ensure_corpus_files(corpus, args.pdf_dir, transport=transport)
    async with service_factory() as service:
        return await run_eval(
            service=service,
            corpus=corpus,
            pdf_paths={path.name: path for path in paths},
            questions=questions,
            retrieval_modes=args.retrieval_modes,
            qa_modes=args.qa_modes,
            top_k=args.top_k,
            rrf_k=args.rrf_k,
            embed_model=embed_model,
            chat_model_name=chat_model_name,
        )


async def run_eval_cli(
    argv: Sequence[str],
    *,
    service_factory: ServiceFactory | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run the benchmark and return its exit code. Argument errors exit with code 2.

    With a custom ``service_factory`` the report has no model names. ``transport`` replaces the
    network when the corpus is downloaded.
    """
    args = build_parser().parse_args(argv)
    embed_model = chat_model_name = ""
    if service_factory is None:
        try:
            settings = load_settings()
        except ValidationError as exc:
            # Only field names: the error's input values could contain secrets.
            fields = sorted({".".join(str(part) for part in err["loc"]) for err in exc.errors()})
            return _error(f"invalid configuration: {', '.join(fields)}")
        service_factory = partial(create_service_context, settings)
        embed_model = settings.ollama_embed_model
        chat_model_name = settings.ollama_chat_model
    try:
        with _output_errors(args.output):
            # Before the run, so that a missing folder does not cost a finished benchmark.
            args.output.parent.mkdir(parents=True, exist_ok=True)
        report = await _run_from_args(
            args,
            service_factory,
            transport,
            embed_model=embed_model,
            chat_model_name=chat_model_name,
        )
        print(format_markdown_tables(report))
        with _output_errors(args.output):
            args.output.write_text(f"{report.model_dump_json(indent=2)}\n", encoding="utf-8")
    except ProviderError:
        return _error("model provider error")
    except StoreError:
        return _error("storage service error")
    except (CitedRagError, ValueError) as exc:
        return _error(str(exc))
    return 0


def main() -> None:
    """Console script entry point."""
    sys.exit(asyncio.run(run_eval_cli(sys.argv[1:])))
