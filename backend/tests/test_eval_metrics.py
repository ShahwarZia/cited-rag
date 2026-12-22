from uuid import uuid4

import pytest
from fakes import make_result
from pydantic import ValidationError

from cited_rag.evals.metrics import (
    failed_qa_case,
    first_matching_rank,
    format_markdown_tables,
    score_qa_case,
    score_retrieval_case,
    summarize_qa,
    summarize_retrieval,
)
from cited_rag.evals.models import (
    EvalQuestion,
    EvalReport,
    QaSummary,
    QueryType,
    RetrievalCaseResult,
    RetrievalSummary,
)
from cited_rag.rag.models import AskResponse, VerifiedCitation
from cited_rag.store.base import SearchMode


def _question(query_type: QueryType = "lexical", *, pages: tuple[int, ...] = (3,)) -> EvalQuestion:
    answerable = query_type != "unanswerable"
    return EvalQuestion(
        id="q1",
        question="What is k1?",
        query_type=query_type,
        answerable=answerable,
        expected_filename="dpr.pdf" if answerable else None,
        expected_pages=list(pages) if answerable else [],
    )


def _citation(
    page_number: int | None = 3, *, filename: str | None = "dpr.pdf", verified: bool = True
) -> VerifiedCitation:
    return VerifiedCitation(
        source_id="S1",
        chunk_id=uuid4(),
        document_id=uuid4(),
        filename=filename,
        source_type="pdf",
        page_number=page_number,
        char_start=0,
        char_end=4,
        quote="text",
        quote_verified=verified,
    )


def _response(
    *citations: VerifiedCitation, mode: SearchMode = "hybrid", dropped: int = 0
) -> AskResponse:
    """A grounded answer with these citations, or a refusal when there are none."""
    return AskResponse(
        grounded=bool(citations),
        answer="answer",
        citations=list(citations),
        dropped_citations=dropped,
        mode=mode,
        retrieved_count=5,
        model="fake-model",
    )


def _retrieval_case(
    query_type: QueryType, rank: int | None, latency_ms: float, mode: SearchMode = "vector"
) -> RetrievalCaseResult:
    """A scored search with the expected page at ``rank``, or not found when it is None."""
    others = [make_result("other", filename="other.pdf", page_number=3) for _ in range(4)]
    if rank is not None:
        others.insert(rank - 1, make_result("match", filename="dpr.pdf", page_number=3))
    return score_retrieval_case(_question(query_type), mode, others, latency_ms=latency_ms)


@pytest.mark.parametrize(
    ("query_type", "answerable", "filename", "pages", "match"),
    [
        ("lexical", True, None, [1], "expected_filename"),
        ("lexical", True, "", [1], "expected_filename"),
        ("semantic", True, "a.pdf", [], "expected_pages"),
        ("semantic", True, "a.pdf", [2, 0], "expected_pages"),
        ("unanswerable", False, "a.pdf", [], "must not name"),
        ("unanswerable", False, None, [1], "must not name"),
        ("unanswerable", True, "a.pdf", [1], "query_type"),
        ("lexical", False, None, [], "query_type"),
    ],
)
def test_question_rejects_inconsistent_labels(
    query_type: QueryType, answerable: bool, filename: str | None, pages: list[int], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        EvalQuestion(
            id="q1",
            question="q?",
            query_type=query_type,
            answerable=answerable,
            expected_filename=filename,
            expected_pages=pages,
        )


def test_first_matching_rank_needs_both_the_file_and_the_page() -> None:
    results = [
        make_result("wrong file", filename="other.pdf", page_number=3),
        make_result("wrong page", filename="dpr.pdf", page_number=4),
        make_result("no source", filename=None, page_number=None),
        make_result("match", filename="dpr.pdf", page_number=3),
        make_result("later match", filename="dpr.pdf", page_number=7),
    ]
    assert first_matching_rank(results, "dpr.pdf", [7, 3]) == 4
    assert first_matching_rank(results, "dpr.pdf", [5]) is None
    assert first_matching_rank([], "dpr.pdf", [3]) is None


def test_score_retrieval_case_hit() -> None:
    results = [
        make_result("other", filename="alce.pdf", page_number=1),
        make_result("match", filename="dpr.pdf", page_number=3),
    ]
    case = score_retrieval_case(_question("semantic"), "keyword", results, latency_ms=12.5)
    assert case == RetrievalCaseResult(
        question_id="q1",
        query_type="semantic",
        mode="keyword",
        answerable=True,
        hit=True,
        reciprocal_rank=0.5,
        latency_ms=12.5,
        top_hits=[("alce.pdf", 1), ("dpr.pdf", 3)],
    )


def test_score_retrieval_case_miss_and_unanswerable() -> None:
    miss = _retrieval_case("lexical", None, 1.0)
    assert (miss.hit, miss.reciprocal_rank) == (False, 0.0)
    unanswerable = _retrieval_case("unanswerable", 1, 1.0)
    assert (unanswerable.hit, unanswerable.reciprocal_rank) == (None, None)
    assert len(unanswerable.top_hits) == 5


def test_score_qa_case_counts_citations() -> None:
    response = _response(
        _citation(3),
        _citation(4, verified=False),
        _citation(5),
        _citation(3, filename="alce.pdf"),
        mode="vector",
        dropped=2,
    )
    case = score_qa_case(_question(pages=(3, 4)), response, latency_s=1.5)
    assert case.mode == "vector"
    assert case.grounded
    assert case.page_hit is True
    assert case.cited_count == 4
    assert case.verified_quote_count == 3
    assert case.expected_page_citations == 2
    assert case.dropped_citations == 2
    assert case.latency_s == 1.5
    assert not case.failed


def test_score_qa_case_without_an_expected_page() -> None:
    assert score_qa_case(_question(), _response(_citation(9)), latency_s=1.0).page_hit is False
    assert score_qa_case(_question(), _response(), latency_s=1.0).page_hit is False
    sourceless = _citation(filename=None, page_number=None)
    wrongly_answered = score_qa_case(
        _question("unanswerable"), _response(sourceless), latency_s=1.0
    )
    assert wrongly_answered.grounded
    assert wrongly_answered.page_hit is None
    assert wrongly_answered.expected_page_citations == 0


def test_failed_qa_case_is_a_miss() -> None:
    case = failed_qa_case(_question(), "vector", latency_s=9.0)
    assert case.failed
    assert case.mode == "vector"
    assert (case.grounded, case.page_hit, case.cited_count) == (False, False, 0)
    assert failed_qa_case(_question("unanswerable"), "vector", latency_s=9.0).page_hit is None


def test_summarize_retrieval() -> None:
    cases = [
        _retrieval_case("lexical", 1, 10.0),
        _retrieval_case("lexical", None, 20.0),
        _retrieval_case("semantic", 2, 30.0),
        _retrieval_case("semantic", 4, 40.0),
        _retrieval_case("unanswerable", None, 100.0),
        _retrieval_case("lexical", None, 999.0, mode="keyword"),  # another mode is ignored
    ]
    assert summarize_retrieval("vector", cases) == RetrievalSummary(
        mode="vector",
        answerable_count=4,
        recall_at_k=0.75,
        mrr_at_k=0.4375,  # (1 + 0 + 1/2 + 1/4) / 4
        lexical_recall_at_k=0.5,
        semantic_recall_at_k=1.0,
        median_latency_ms=30.0,
    )


def test_summarize_retrieval_without_cases() -> None:
    assert summarize_retrieval("hybrid", []) == RetrievalSummary(
        mode="hybrid",
        answerable_count=0,
        recall_at_k=0.0,
        mrr_at_k=0.0,
        lexical_recall_at_k=None,
        semantic_recall_at_k=None,
        median_latency_ms=0.0,
    )


def test_summarize_qa() -> None:
    answerable, unanswerable = _question(), _question("unanswerable")
    cases = [
        score_qa_case(
            answerable,
            _response(_citation(3), _citation(8, verified=False), dropped=1),
            latency_s=2.0,
        ),
        score_qa_case(answerable, _response(), latency_s=4.0),
        score_qa_case(answerable, _response(_citation(8)), latency_s=6.0),
        failed_qa_case(answerable, "hybrid", latency_s=300.0),
        score_qa_case(unanswerable, _response(dropped=2), latency_s=8.0),
        score_qa_case(unanswerable, _response(_citation(3, verified=False)), latency_s=10.0),
        failed_qa_case(unanswerable, "hybrid", latency_s=300.0),
        failed_qa_case(answerable, "vector", latency_s=300.0),  # another mode is ignored
    ]
    summary = summarize_qa("hybrid", cases)
    assert summary == QaSummary(
        mode="hybrid",
        answerable_count=4,
        unanswerable_count=3,
        failed_count=2,
        grounded_rate=0.5,
        citation_page_accuracy=0.25,
        citation_precision=1 / 3,  # the unanswerable question's citation is left out
        quote_verification_rate=0.5,  # 2 of 4 citations over all questions
        refusal_accuracy=1 / 3,  # the failed case is not a refusal
        total_dropped_citations=3,
        median_latency_s=6.0,
    )


def test_summarize_qa_without_cases() -> None:
    assert summarize_qa("vector", []) == QaSummary(
        mode="vector",
        answerable_count=0,
        unanswerable_count=0,
        failed_count=0,
        grounded_rate=0.0,
        citation_page_accuracy=0.0,
        citation_precision=None,
        quote_verification_rate=None,
        refusal_accuracy=None,
        total_dropped_citations=0,
        median_latency_s=None,
    )


def test_summarize_qa_when_every_case_failed() -> None:
    cases = [
        failed_qa_case(_question(), "vector", latency_s=5.0),
        failed_qa_case(_question("unanswerable"), "vector", latency_s=5.0),
    ]
    summary = summarize_qa("vector", cases)
    assert summary.failed_count == 2
    assert summary.refusal_accuracy == 0.0
    assert summary.median_latency_s is None


def _report(*, qa: list[QaSummary]) -> EvalReport:
    retrieval = [
        RetrievalSummary(
            mode="vector",
            answerable_count=15,
            recall_at_k=0.8,
            mrr_at_k=2 / 3,
            lexical_recall_at_k=5 / 7,
            semantic_recall_at_k=0.875,
            median_latency_ms=41.26,
        ),
        RetrievalSummary(
            mode="keyword",
            answerable_count=15,
            recall_at_k=1.0,
            mrr_at_k=1.0,
            lexical_recall_at_k=None,
            semantic_recall_at_k=1.0,
            median_latency_ms=3.0,
        ),
    ]
    return EvalReport(
        top_k=5,
        rrf_k=60,
        embed_model="embed",
        chat_model="chat",
        retrieval=retrieval,
        qa=qa,
        retrieval_cases=[],
        qa_cases=[],
    )


RETRIEVAL_MARKDOWN = """\
### Retrieval

| Mode | Recall@5 | Lexical | Semantic | MRR@5 | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| vector | 80.0% | 71.4% | 87.5% | 0.667 | 41.3 |
| keyword | 100.0% | n/a | 100.0% | 1.000 | 3.0 |"""

QA_MARKDOWN = """\
### Grounded Q&A

| Mode | Grounded | Page Cit. Acc. | Quote Verif. | Refusal Acc. | Dropped | Median s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vector | 93.3% | 80.0% | 90.9% | 66.7% | 2 | 12.35 |
| hybrid | 0.0% | 0.0% | n/a | 0.0% | 0 | n/a |

Failed asks: vector 0/18, hybrid 18/18"""


def test_format_markdown_tables() -> None:
    qa = [
        QaSummary(
            mode="vector",
            answerable_count=15,
            unanswerable_count=3,
            failed_count=0,
            grounded_rate=14 / 15,
            citation_page_accuracy=0.8,
            citation_precision=0.75,
            quote_verification_rate=10 / 11,
            refusal_accuracy=2 / 3,
            total_dropped_citations=2,
            median_latency_s=12.349,
        ),
        QaSummary(
            mode="hybrid",
            answerable_count=15,
            unanswerable_count=3,
            failed_count=18,
            grounded_rate=0.0,
            citation_page_accuracy=0.0,
            citation_precision=None,
            quote_verification_rate=None,
            refusal_accuracy=0.0,
            total_dropped_citations=0,
            median_latency_s=None,
        ),
    ]
    assert format_markdown_tables(_report(qa=qa)) == f"{RETRIEVAL_MARKDOWN}\n\n{QA_MARKDOWN}"


def test_format_markdown_tables_without_qa() -> None:
    assert format_markdown_tables(_report(qa=[])) == RETRIEVAL_MARKDOWN
