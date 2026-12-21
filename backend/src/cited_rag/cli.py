"""Thin command-line interface over RagService."""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import get_args
from uuid import UUID

from pydantic import ValidationError

from cited_rag.config import ServiceFactory, create_service_context, load_settings
from cited_rag.errors import CitedRagError, ProviderError, StoreError
from cited_rag.rag.models import AskResponse, VerifiedCitation
from cited_rag.rag.service import RagService
from cited_rag.store.base import SearchMode


def build_parser() -> argparse.ArgumentParser:
    """Build the ``cited-rag`` argument parser."""
    parser = argparse.ArgumentParser(prog="cited-rag", description="Ask questions about your PDFs.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="ingest a PDF file")
    ingest.add_argument("pdf_path", type=Path)

    commands.add_parser("list", help="list ingested documents")

    delete = commands.add_parser("delete", help="delete a document by id")
    delete.add_argument("document_id", type=UUID)

    ask = commands.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=get_args(SearchMode), default="hybrid")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--json", action="store_true", help="print the full response as JSON")
    return parser


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _format_citation(number: int, citation: VerifiedCitation) -> str:
    source = citation.filename or citation.source_type
    if citation.page_number is not None:
        source = f"{source}, p. {citation.page_number}"
    line = f'  [{number}] [{source}] "{citation.quote}"'
    return line if citation.quote_verified else f"{line} (unverified)"


def _format_answer(response: AskResponse) -> str:
    if not response.citations:
        return response.answer
    lines = [response.answer, "", "Sources:"]
    lines += [_format_citation(n, c) for n, c in enumerate(response.citations, start=1)]
    return "\n".join(lines)


async def _dispatch(args: argparse.Namespace, service: RagService) -> int:
    match args.command:
        case "ingest":
            result = await service.ingest_file(args.pdf_path)
            document = result.document
            print(f"Ingested {document.filename} ({result.chunk_count} chunks)")
            print(f"id: {document.id}")
        case "list":
            documents = await service.list_documents()
            if not documents:
                print("No documents.")
            for doc in documents:
                created = doc.created_at.strftime("%Y-%m-%d %H:%M")
                print(f"{doc.id}  {doc.filename}  {doc.page_count} pages  {created}")
        case "delete":
            if not await service.delete_document(args.document_id):
                return _error(f"document not found: {args.document_id}")
            print(f"Deleted {args.document_id}")
        case _:
            response = await service.ask(args.question, mode=args.mode, top_k=args.top_k)
            print(response.model_dump_json(indent=2) if args.json else _format_answer(response))
    return 0


async def run_cli(argv: Sequence[str], *, service_factory: ServiceFactory | None = None) -> int:
    """Run the CLI and return its exit code. Argument errors exit with code 2."""
    args = build_parser().parse_args(argv)
    if service_factory is None:
        try:
            settings = load_settings()
        except ValidationError as exc:
            # Only field names: the error's input values could contain secrets.
            fields = sorted({".".join(str(part) for part in err["loc"]) for err in exc.errors()})
            return _error(f"invalid configuration: {', '.join(fields)}")
        service_factory = partial(create_service_context, settings)
    try:
        async with service_factory() as service:
            return await _dispatch(args, service)
    except ProviderError:
        return _error("model provider error")
    except StoreError:
        return _error("storage service error")
    except ValidationError:
        return _error("invalid input")
    except (CitedRagError, ValueError) as exc:
        return _error(str(exc))


def main() -> None:
    """Console script entry point."""
    sys.exit(asyncio.run(run_cli(sys.argv[1:])))
