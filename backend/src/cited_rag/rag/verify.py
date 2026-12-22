"""Parsing and deterministic verification of model answers."""

import re
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from uuid import UUID

from pydantic import ValidationError

from cited_rag.errors import ProviderError
from cited_rag.rag.models import AskResponse, RawAnswer, VerifiedCitation
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.store.base import SearchMode, SearchResult

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
# An inline source marker in the answer, such as [S1] or [S1, S2].
_MARKER = r"\[S\d+(?:\s*,\s*S\d+)*\]"
# Adjacent markers such as [S1][S2] or [S1] [S2], with the spaces or tabs around them.
_MARKER_RUN = re.compile(
    rf"(?P<before>[ \t]*)(?P<run>{_MARKER}(?:[ \t]*{_MARKER})*)(?P<after>[ \t]*)"
)
_SOURCE_ID = re.compile(r"S\d+")
# A removed marker run before one of these takes its spaces with it, so no "word ." is left.
_GAP_CLOSERS = frozenset(".,;:?!\r\n")


def _normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def _sanitize_answer_markers(answer: str, valid_ids: AbstractSet[str]) -> str:
    """Keep only inline markers whose source ID is in ``valid_ids``, written as [S1][S2].

    A run with no valid ID is removed with the spaces around it; between two words it leaves
    one space. Text outside markers and line breaks are never changed.
    """

    def replace(match: re.Match[str]) -> str:
        kept = dict.fromkeys(i for i in _SOURCE_ID.findall(match["run"]) if i in valid_ids)
        if kept:
            return match["before"] + "".join(f"[{i}]" for i in kept) + match["after"]
        start, end = match.span()
        at_line_start = start == 0 or answer[start - 1] == "\n"
        before_gap_closer = end == len(answer) or answer[end] in _GAP_CLOSERS
        if at_line_start or before_gap_closer or not (match["before"] or match["after"]):
            return ""
        return " "

    return _MARKER_RUN.sub(replace, answer)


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

    # Sanitized before the refusal check, so an answer of only dropped markers is refused.
    valid_ids = {c.source_id for c in citations}
    answer = _sanitize_answer_markers(raw.answer, valid_ids).strip()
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
