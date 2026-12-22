from uuid import uuid4

from cited_rag.store.queries import build_hybrid_query, build_keyword_query, build_vector_query

DOC_FILTER = "document_id = ANY(%(document_ids)s)"
SOURCE_FILTER = "source_type = ANY(%(source_types)s)"
EMBEDDING = [0.1, 0.2, 0.3]
ANY_WORD_TSQUERY = (
    "replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | ')::tsquery AS tsq"
)


def test_vector_query_without_filters() -> None:
    sql, params = build_vector_query(query_embedding=EMBEDDING, top_k=3)
    assert "1 - (embedding <=> %(query_embedding)s::vector) AS score" in sql
    assert "ORDER BY embedding <=> %(query_embedding)s::vector" in sql
    assert "LIMIT %(top_k)s" in sql
    assert "LEFT JOIN documents d ON d.id = c.document_id" in sql
    assert "WHERE" not in sql
    assert params == {"query_embedding": EMBEDDING, "top_k": 3}


def test_vector_query_copies_embedding_to_list() -> None:
    _, params = build_vector_query(query_embedding=(1.0, 2.0), top_k=1)
    assert params["query_embedding"] == [1.0, 2.0]


def test_vector_query_with_document_filter() -> None:
    ids = [uuid4()]
    sql, params = build_vector_query(query_embedding=EMBEDDING, top_k=3, document_ids=ids)
    assert f"WHERE {DOC_FILTER}" in sql
    assert SOURCE_FILTER not in sql
    assert params["document_ids"] == ids


def test_vector_query_with_source_filter() -> None:
    sql, params = build_vector_query(query_embedding=EMBEDDING, top_k=3, source_types=["note"])
    assert f"WHERE {SOURCE_FILTER}" in sql
    assert DOC_FILTER not in sql
    assert params["source_types"] == ["note"]


def test_vector_query_with_both_filters() -> None:
    sql, params = build_vector_query(
        query_embedding=EMBEDDING, top_k=3, document_ids=[uuid4()], source_types=["pdf"]
    )
    assert f"WHERE {DOC_FILTER} AND {SOURCE_FILTER}" in sql
    assert set(params) == {"query_embedding", "top_k", "document_ids", "source_types"}


def test_empty_filter_list_is_still_applied() -> None:
    sql, params = build_vector_query(query_embedding=EMBEDDING, top_k=3, document_ids=[])
    assert DOC_FILTER in sql
    assert params["document_ids"] == []


def test_keyword_query_without_filters() -> None:
    sql, params = build_keyword_query(query_text="cats", top_k=4)
    assert ANY_WORD_TSQUERY in sql
    assert "ts_rank(fts, q.tsq) AS score" in sql
    assert "WHERE fts @@ q.tsq" in sql
    assert "LIMIT %(top_k)s" in sql
    assert params == {"query_text": "cats", "top_k": 4}


def test_keyword_query_with_both_filters() -> None:
    ids = [uuid4()]
    sql, params = build_keyword_query(
        query_text="cats", top_k=4, document_ids=ids, source_types=["pdf", "note"]
    )
    assert f"AND {DOC_FILTER} AND {SOURCE_FILTER}" in sql
    assert params["document_ids"] == ids
    assert params["source_types"] == ["pdf", "note"]


def test_keyword_query_with_single_filters() -> None:
    sql, _ = build_keyword_query(query_text="x", top_k=1, document_ids=[uuid4()])
    assert DOC_FILTER in sql
    assert SOURCE_FILTER not in sql
    sql, _ = build_keyword_query(query_text="x", top_k=1, source_types=["note"])
    assert SOURCE_FILTER in sql
    assert DOC_FILTER not in sql


def test_hybrid_query_structure_and_params() -> None:
    sql, params = build_hybrid_query(
        query_text="cats", query_embedding=EMBEDDING, top_k=5, rrf_k=60
    )
    assert "vector_hits AS" in sql
    assert "keyword_hits AS" in sql
    assert ANY_WORD_TSQUERY in sql
    assert "ORDER BY ts_rank(fts, q.tsq) DESC, id" in sql
    assert "WHERE fts @@ q.tsq" in sql
    assert "FULL OUTER JOIN keyword_hits k ON k.id = v.id" in sql
    assert "COALESCE(1.0 / (%(rrf_k)s + v.vector_rank), 0.0)" in sql
    assert "COALESCE(1.0 / (%(rrf_k)s + k.keyword_rank), 0.0)" in sql
    assert "LEFT JOIN documents d ON d.id = c.document_id" in sql
    assert sql.count("LIMIT %(candidate_limit)s") == 2
    assert sql.rstrip().endswith("LIMIT %(top_k)s")
    assert DOC_FILTER not in sql
    assert SOURCE_FILTER not in sql
    assert params == {
        "query_text": "cats",
        "query_embedding": EMBEDDING,
        "top_k": 5,
        "candidate_limit": 20,
        "rrf_k": 60,
    }


def test_hybrid_query_applies_filters_inside_both_ctes() -> None:
    ids = [uuid4()]
    sql, params = build_hybrid_query(
        query_text="cats",
        query_embedding=EMBEDDING,
        top_k=2,
        rrf_k=10,
        document_ids=ids,
        source_types=["pdf"],
    )
    assert sql.count(DOC_FILTER) == 2
    assert sql.count(SOURCE_FILTER) == 2
    vector_cte, keyword_cte = sql.split("keyword_hits AS", 1)
    assert DOC_FILTER in vector_cte
    assert SOURCE_FILTER in vector_cte
    assert DOC_FILTER in keyword_cte
    assert SOURCE_FILTER in keyword_cte
    assert params["candidate_limit"] == 8
    assert params["rrf_k"] == 10
    assert params["document_ids"] == ids
    assert params["source_types"] == ["pdf"]


def test_hybrid_query_with_single_filter() -> None:
    sql, _ = build_hybrid_query(
        query_text="x", query_embedding=EMBEDDING, top_k=1, rrf_k=1, source_types=["note"]
    )
    assert sql.count(SOURCE_FILTER) == 2
    assert DOC_FILTER not in sql
