"""Parsing and deterministic verification of model answers."""

import re
from collections.abc import Mapping
from uuid import UUID

from pydantic import ValidationError

from cited_rag.errors import ProviderError
from cited_rag.rag.models import AskResponse, RawAnswer, VerifiedCitation
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.store.base import SearchMode, SearchResult

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def parse_raw_answer(content: str) -> RawAnswer:
    """Parse the model's JSON answer, tolerating a surrounding markdown code fence."""
    text = content.strip()
    if match := _FENCE.match(text):
        text = match.group(1)
    try:
        return RawAnswer.model_validate_json(text)
    except ValidationError:
        raise ProviderError("Model returned invalid structured answer") from None


def verify_answer(
    raw: RawAnswer,
    source_map: Mapping[str, SearchResult],
    *,
    mode: SearchMode,
    retrieved_count: int,
    model: str,
) -> AskResponse:
    """Check citations against the retrieved chunks and refuse when nothing supports the answer.

    Citation metadata always comes from ``source_map``; only the source ID and quote are taken
    from the model.
    """
    dropped = 0
    seen: set[tuple[UUID, str]] = set()
    citations: list[VerifiedCitation] = []
    for citation in raw.citations:
        source_id = citation.source_id.strip()
        result = source_map.get(source_id)
        if result is None:
            dropped += 1
            continue
        norm_quote = _normalize(citation.quote)
        key = (result.chunk_id, norm_quote)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            VerifiedCitation(
                source_id=source_id,
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                filename=result.filename,
                source_type=result.source_type,
                page_number=result.page_number,
                char_start=result.char_start,
                char_end=result.char_end,
                quote=citation.quote,
                quote_verified=bool(norm_quote) and norm_quote in _normalize(result.text),
            )
        )

    answer = raw.answer.strip()
    if not raw.grounded or not citations or not answer:
        return AskResponse(
            grounded=False,
            answer=NOT_FOUND_ANSWER,
            citations=[],
            dropped_citations=dropped,
            mode=mode,
            retrieved_count=retrieved_count,
            model=model,
        )
    return AskResponse(
        grounded=True,
        answer=answer,
        citations=citations,
        dropped_citations=dropped,
        mode=mode,
        retrieved_count=retrieved_count,
        model=model,
    )
