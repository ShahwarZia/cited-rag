"""Deterministic scoring of retrieval and grounded Q&A, and Markdown tables of the results."""

from collections.abc import Iterable, Sequence
from statistics import fmean, median

from cited_rag.evals.models import (
    EvalQuestion,
    EvalReport,
    QaCaseResult,
    QaSummary,
    RetrievalCaseResult,
    RetrievalSummary,
)
from cited_rag.rag.models import AskResponse
from cited_rag.store.base import SearchMode, SearchResult


def first_matching_rank(
    results: Sequence[SearchResult], expected_filename: str, expected_pages: Sequence[int]
) -> int | None:
    """Return the 1-based rank of the first result on an expected page, or None."""
    for rank, result in enumerate(results, start=1):
        if result.filename == expected_filename and result.page_number in expected_pages:
            return rank
    return None


def score_retrieval_case(
    question: EvalQuestion,
    mode: SearchMode,
    results: Sequence[SearchResult],
    *,
    latency_ms: float,
) -> RetrievalCaseResult:
    """Score one search against the question's expected pages."""
    hit: bool | None = None
    reciprocal_rank: float | None = None
    if question.expected_filename is not None:  # set exactly when the question is answerable
        rank = first_matching_rank(results, question.expected_filename, question.expected_pages)
        hit = rank is not None
        reciprocal_rank = 0.0 if rank is None else 1 / rank
    return RetrievalCaseResult(
        question_id=question.id,
        query_type=question.query_type,
        mode=mode,
        answerable=question.answerable,
        hit=hit,
        reciprocal_rank=reciprocal_rank,
        latency_ms=latency_ms,
        top_hits=[(result.filename, result.page_number) for result in results],
    )


def score_qa_case(
    question: EvalQuestion, response: AskResponse, *, latency_s: float
) -> QaCaseResult:
    """Score one answer by its citations and by whether it was grounded."""
    expected_page_citations = sum(
        citation.filename == question.expected_filename
        and citation.page_number in question.expected_pages
        for citation in response.citations
    )
    return QaCaseResult(
        question_id=question.id,
        query_type=question.query_type,
        mode=response.mode,
        answerable=question.answerable,
        grounded=response.grounded,
        page_hit=expected_page_citations > 0 if question.answerable else None,
        cited_count=len(response.citations),
        verified_quote_count=sum(citation.quote_verified for citation in response.citations),
        expected_page_citations=expected_page_citations,
        dropped_citations=response.dropped_citations,
        latency_s=latency_s,
    )


def failed_qa_case(question: EvalQuestion, mode: SearchMode, *, latency_s: float) -> QaCaseResult:
    """Record a question whose answer raised an error, as a miss without citations."""
    return QaCaseResult(
        question_id=question.id,
        query_type=question.query_type,
        mode=mode,
        answerable=question.answerable,
        grounded=False,
        page_hit=False if question.answerable else None,
        cited_count=0,
        verified_quote_count=0,
        expected_page_citations=0,
        dropped_citations=0,
        latency_s=latency_s,
        failed=True,
    )


def _ratio(part: int, whole: int) -> float | None:
    """Return ``part / whole``, or None when there is nothing to measure."""
    return part / whole if whole else None


def _recall(cases: Sequence[RetrievalCaseResult]) -> float | None:
    return _ratio(sum(case.hit is True for case in cases), len(cases))


def summarize_retrieval(mode: SearchMode, cases: Sequence[RetrievalCaseResult]) -> RetrievalSummary:
    """Summarize the cases of one mode.

    Recall@k is the share of answerable questions with at least one expected page in the top k.
    """
    cases = [case for case in cases if case.mode == mode]
    answerable = [case for case in cases if case.answerable]
    return RetrievalSummary(
        mode=mode,
        answerable_count=len(answerable),
        recall_at_k=_recall(answerable) or 0.0,
        mrr_at_k=fmean(case.reciprocal_rank or 0.0 for case in answerable) if answerable else 0.0,
        lexical_recall_at_k=_recall([c for c in answerable if c.query_type == "lexical"]),
        semantic_recall_at_k=_recall([c for c in answerable if c.query_type == "semantic"]),
        median_latency_ms=median(case.latency_ms for case in cases) if cases else 0.0,
    )


def summarize_qa(mode: SearchMode, cases: Sequence[QaCaseResult]) -> QaSummary:
    """Summarize the cases of one mode.

    A failed case is a miss: it never counts as a correct refusal, and its latency is left out.
    """
    cases = [case for case in cases if case.mode == mode]
    answerable = [case for case in cases if case.answerable]
    unanswerable = [case for case in cases if not case.answerable]
    latencies = [case.latency_s for case in cases if not case.failed]
    return QaSummary(
        mode=mode,
        answerable_count=len(answerable),
        unanswerable_count=len(unanswerable),
        failed_count=sum(case.failed for case in cases),
        grounded_rate=_ratio(sum(c.grounded for c in answerable), len(answerable)) or 0.0,
        citation_page_accuracy=(
            _ratio(sum(c.page_hit is True for c in answerable), len(answerable)) or 0.0
        ),
        citation_precision=_ratio(
            sum(c.expected_page_citations for c in answerable),
            sum(c.cited_count for c in answerable),
        ),
        quote_verification_rate=_ratio(
            sum(c.verified_quote_count for c in cases), sum(c.cited_count for c in cases)
        ),
        refusal_accuracy=_ratio(
            sum(not c.grounded and not c.failed for c in unanswerable), len(unanswerable)
        ),
        total_dropped_citations=sum(case.dropped_citations for case in cases),
        median_latency_s=median(latencies) if latencies else None,
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Render a Markdown table with a left-aligned first column and right-aligned numbers."""
    divider = ["---", *["---:"] * (len(header) - 1)]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in [header, divider, *rows])


def _retrieval_table(report: EvalReport) -> str:
    k = report.top_k
    return _table(
        ["Mode", f"Recall@{k}", "Lexical", "Semantic", f"MRR@{k}", "Median ms"],
        [
            [
                summary.mode,
                _percent(summary.recall_at_k),
                _percent(summary.lexical_recall_at_k),
                _percent(summary.semantic_recall_at_k),
                f"{summary.mrr_at_k:.3f}",
                f"{summary.median_latency_ms:.1f}",
            ]
            for summary in report.retrieval
        ],
    )


def _qa_table(report: EvalReport) -> str:
    return _table(
        [
            "Mode",
            "Grounded",
            "Page Cit. Acc.",
            "Quote Verif.",
            "Refusal Acc.",
            "Dropped",
            "Median s",
        ],
        [
            [
                summary.mode,
                _percent(summary.grounded_rate),
                _percent(summary.citation_page_accuracy),
                _percent(summary.quote_verification_rate),
                _percent(summary.refusal_accuracy),
                str(summary.total_dropped_citations),
                "n/a" if summary.median_latency_s is None else f"{summary.median_latency_s:.2f}",
            ]
            for summary in report.qa
        ],
    )


def _failed_line(report: EvalReport) -> str:
    counts = (
        f"{s.mode} {s.failed_count}/{s.answerable_count + s.unanswerable_count}" for s in report.qa
    )
    return f"Failed asks: {', '.join(counts)}"


def format_markdown_tables(report: EvalReport) -> str:
    """Render the summaries as Markdown; the Q&A part is left out when no Q&A was run."""
    blocks = ["### Retrieval", _retrieval_table(report)]
    if report.qa:
        blocks += ["### Grounded Q&A", _qa_table(report), _failed_line(report)]
    return "\n\n".join(blocks)
