import pytest
from fakes import answer_json, make_result

from cited_rag.errors import ProviderError
from cited_rag.rag.models import RawAnswer, RawCitation
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.rag.verify import parse_raw_answer, verify_answer

CHUNK = make_result(
    "The  Quick brown\nfox jumps over the lazy dog.", filename="f.pdf", page_number=4
)
SOURCES = {"S1": CHUNK}
# The marker tests cite S1 and S2 only: S3 is retrieved but uncited, S9 was never retrieved.
THREE_SOURCES = {
    "S1": CHUNK,
    "S2": make_result("A lazy dog sleeps.", filename="g.pdf", page_number=2),
    "S3": make_result("Cats purr.", filename="h.pdf", page_number=7),
}


def _raw(grounded: bool, answer: str, *citations: tuple[str, str]) -> RawAnswer:
    return RawAnswer(
        grounded=grounded,
        answer=answer,
        citations=[RawCitation(source_id=sid, quote=q) for sid, q in citations],
    )


@pytest.mark.parametrize(
    "content",
    [
        answer_json(True, "Yes"),
        f"```json\n{answer_json(True, 'Yes')}\n```",
        f"  ```\n{answer_json(True, 'Yes')}```  ",
        f"```JSON {answer_json(True, 'Yes')} ```",
    ],
)
def test_parse_raw_answer_accepts_plain_and_fenced(content: str) -> None:
    assert parse_raw_answer(content) == RawAnswer(grounded=True, answer="Yes")


@pytest.mark.parametrize("content", ["", "not json", '{"answer": "x"}', "```json\n{```"])
def test_parse_raw_answer_rejects_invalid(content: str) -> None:
    with pytest.raises(ProviderError, match="invalid structured answer") as info:
        parse_raw_answer(content)
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__


def test_grounded_answer_with_verified_quote() -> None:
    response = verify_answer(
        _raw(True, "  A fox jumps.  ", (" S1 ", "quick BROWN fox  jumps")),
        SOURCES,
        mode="vector",
        retrieved_count=3,
        model="m",
    )
    assert response.grounded
    assert response.answer == "A fox jumps."
    assert response.mode == "vector"
    assert response.retrieved_count == 3
    assert response.model == "m"
    assert response.dropped_citations == 0
    [citation] = response.citations
    assert citation.source_id == "S1"
    assert citation.quote == "quick BROWN fox  jumps"
    assert citation.quote_verified
    assert (citation.chunk_id, citation.document_id) == (CHUNK.chunk_id, CHUNK.document_id)
    assert (citation.filename, citation.page_number) == ("f.pdf", 4)
    assert citation.source_type == "pdf"
    assert (citation.char_start, citation.char_end) == (CHUNK.char_start, CHUNK.char_end)


@pytest.mark.parametrize("quote", ["a cat sleeps", "   "])
def test_unverified_quote_is_kept_but_flagged(quote: str) -> None:
    response = verify_answer(
        _raw(True, "Answer", ("S1", quote)), SOURCES, mode="hybrid", retrieved_count=1, model="m"
    )
    assert response.grounded
    assert not response.citations[0].quote_verified


def test_invented_source_id_is_dropped() -> None:
    response = verify_answer(
        _raw(True, "Answer", ("S7", "fox"), ("S1", "lazy dog")),
        SOURCES,
        mode="hybrid",
        retrieved_count=1,
        model="m",
    )
    assert response.grounded
    assert response.dropped_citations == 1
    assert [c.quote for c in response.citations] == ["lazy dog"]


def test_all_citations_dropped_forces_refusal() -> None:
    response = verify_answer(
        _raw(True, "Made up", ("S2", "x"), ("1", "y")),
        SOURCES,
        mode="keyword",
        retrieved_count=1,
        model="m",
    )
    assert not response.grounded
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
    assert response.dropped_citations == 2
    assert response.mode == "keyword"
    assert response.model == "m"


@pytest.mark.parametrize(
    "raw",
    [
        _raw(False, "Not here", ("S1", "fox")),
        _raw(True, "   ", ("S1", "fox")),
        _raw(True, "No citations"),
    ],
)
def test_refusal_cases(raw: RawAnswer) -> None:
    response = verify_answer(raw, SOURCES, mode="hybrid", retrieved_count=1, model="m")
    assert not response.grounded
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []


def test_duplicate_citations_removed_preserving_order() -> None:
    response = verify_answer(
        _raw(True, "A", ("S1", "Lazy  dog"), ("S1", "fox"), ("S1", "lazy dog")),
        SOURCES,
        mode="hybrid",
        retrieved_count=1,
        model="m",
    )
    assert [c.quote for c in response.citations] == ["Lazy  dog", "fox"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Fox [S1].", "Fox [S1]."),
        ("Fox [S1, S2].", "Fox [S1][S2]."),
        ("Fox [S1,S9] [S3].", "Fox [S1]."),
        ("Fox [S2] [S1][S2].", "Fox [S2][S1]."),
        ("Fox [S9].", "Fox."),
        ("Fox [S9] .", "Fox."),
        ("Fox [S3], dog.", "Fox, dog."),
        ("Fox [S9] jumps.", "Fox jumps."),
        ("[S9] Fox.", "Fox."),
        ("One [S1].\n[S9] Two [S3]\nThree.", "One [S1].\nTwo\nThree."),
        ("Edit the .gitignore  file [S1].", "Edit the .gitignore  file [S1]."),
    ],
)
def test_inline_markers_are_kept_normalized_or_removed(answer: str, expected: str) -> None:
    response = verify_answer(
        _raw(True, answer, ("S1", "fox"), ("S2", "lazy dog")),
        THREE_SOURCES,
        mode="hybrid",
        retrieved_count=3,
        model="m",
    )
    assert response.grounded
    assert response.answer == expected


def test_answer_of_only_removed_markers_is_refused() -> None:
    response = verify_answer(
        _raw(True, " [S9] [S3] ", ("S1", "fox")),
        THREE_SOURCES,
        mode="hybrid",
        retrieved_count=3,
        model="m",
    )
    assert not response.grounded
    assert response.answer == NOT_FOUND_ANSWER
    assert response.citations == []
