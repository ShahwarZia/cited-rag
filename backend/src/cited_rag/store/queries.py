"""Pure SQL builders for chunk search.

Every builder returns ``(sql, params)`` using psycopg named placeholders. User values only ever
travel through ``params``; the SQL text is assembled from fixed fragments.
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from cited_rag.models import SourceType

CANDIDATE_MULTIPLIER = 4

_SELECT_COLUMNS = (
    "c.id AS chunk_id, c.document_id, d.filename, c.source_type, c.chunk_index, "
    "c.page_number, c.char_start, c.char_end, c.text"
)


def _filters(
    document_ids: Sequence[UUID] | None,
    source_types: Sequence[SourceType] | None,
) -> tuple[list[str], dict[str, Any]]:
    """Return optional WHERE clauses and their params. ``None`` means no filter."""
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if document_ids is not None:
        clauses.append("document_id = ANY(%(document_ids)s)")
        params["document_ids"] = list(document_ids)
    if source_types is not None:
        clauses.append("source_type = ANY(%(source_types)s)")
        params["source_types"] = list(source_types)
    return clauses, params


def _where(clauses: list[str]) -> str:
    return f"WHERE {' AND '.join(clauses)}" if clauses else ""


def build_vector_query(
    *,
    query_embedding: Sequence[float],
    top_k: int,
    document_ids: Sequence[UUID] | None = None,
    source_types: Sequence[SourceType] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Nearest chunks by cosine similarity (``1 - cosine distance``)."""
    clauses, params = _filters(document_ids, source_types)
    sql = f"""
WITH hits AS (
    SELECT id, 1 - (embedding <=> %(query_embedding)s::vector) AS score
    FROM chunks
    {_where(clauses)}
    ORDER BY embedding <=> %(query_embedding)s::vector
    LIMIT %(top_k)s
)
SELECT {_SELECT_COLUMNS}, h.score
FROM hits h
JOIN chunks c ON c.id = h.id
LEFT JOIN documents d ON d.id = c.document_id
ORDER BY h.score DESC, c.id
""".strip()
    params |= {"query_embedding": list(query_embedding), "top_k": top_k}
    return sql, params


def build_keyword_query(
    *,
    query_text: str,
    top_k: int,
    document_ids: Sequence[UUID] | None = None,
    source_types: Sequence[SourceType] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Best full-text matches ranked by ``ts_rank_cd``."""
    clauses, params = _filters(document_ids, source_types)
    clauses.insert(0, "fts @@ websearch_to_tsquery('english', %(query_text)s)")
    sql = f"""
WITH hits AS (
    SELECT id, ts_rank_cd(fts, websearch_to_tsquery('english', %(query_text)s)) AS score
    FROM chunks
    {_where(clauses)}
    ORDER BY score DESC, id
    LIMIT %(top_k)s
)
SELECT {_SELECT_COLUMNS}, h.score
FROM hits h
JOIN chunks c ON c.id = h.id
LEFT JOIN documents d ON d.id = c.document_id
ORDER BY h.score DESC, c.id
""".strip()
    params |= {"query_text": query_text, "top_k": top_k}
    return sql, params


def build_hybrid_query(
    *,
    query_text: str,
    query_embedding: Sequence[float],
    top_k: int,
    rrf_k: int,
    document_ids: Sequence[UUID] | None = None,
    source_types: Sequence[SourceType] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Reciprocal rank fusion of vector and keyword candidates.

    Each side contributes ``top_k * 4`` candidates, with the optional filters applied inside
    both CTEs so filtered-out chunks never consume candidate slots.
    """
    clauses, params = _filters(document_ids, source_types)
    keyword_clauses = ["fts @@ websearch_to_tsquery('english', %(query_text)s)", *clauses]
    sql = f"""
WITH vector_hits AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(query_embedding)s::vector) AS vector_rank
    FROM chunks
    {_where(clauses)}
    ORDER BY embedding <=> %(query_embedding)s::vector
    LIMIT %(candidate_limit)s
),
keyword_hits AS (
    SELECT id, row_number() OVER (
        ORDER BY ts_rank_cd(fts, websearch_to_tsquery('english', %(query_text)s)) DESC, id
    ) AS keyword_rank
    FROM chunks
    {_where(keyword_clauses)}
    ORDER BY keyword_rank
    LIMIT %(candidate_limit)s
),
fused AS (
    SELECT
        COALESCE(v.id, k.id) AS id,
        COALESCE(1.0 / (%(rrf_k)s + v.vector_rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s + k.keyword_rank), 0.0) AS score
    FROM vector_hits v
    FULL OUTER JOIN keyword_hits k ON k.id = v.id
)
SELECT {_SELECT_COLUMNS}, f.score
FROM fused f
JOIN chunks c ON c.id = f.id
LEFT JOIN documents d ON d.id = c.document_id
ORDER BY f.score DESC, c.id
LIMIT %(top_k)s
""".strip()
    params |= {
        "query_text": query_text,
        "query_embedding": list(query_embedding),
        "top_k": top_k,
        "candidate_limit": top_k * CANDIDATE_MULTIPLIER,
        "rrf_k": rrf_k,
    }
    return sql, params
