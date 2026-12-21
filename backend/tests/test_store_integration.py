import hashlib
import os
from uuid import uuid4

import pytest

from cited_rag.models import PageText, ParsedDocument, TextChunk
from cited_rag.store import PostgresChunkStore

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="DATABASE_URL is not set"),
]

DIMS = 768


def one_hot(index: int) -> list[float]:
    vector = [0.0] * DIMS
    vector[index] = 1.0
    return vector


async def test_store_round_trip_against_live_postgres() -> None:
    content_hash = hashlib.sha256(uuid4().bytes).hexdigest()
    doc = ParsedDocument(
        filename="integration.pdf",
        content_hash=content_hash,
        page_count=1,
        pages=(PageText(page_number=1, text="cats purr softly quantum chromodynamics"),),
    )
    chunks = [
        TextChunk(
            source_type="pdf",
            chunk_index=0,
            page_number=1,
            char_start=0,
            char_end=15,
            text="cats purr softly",
        ),
        TextChunk(
            source_type="pdf",
            chunk_index=1,
            page_number=1,
            char_start=16,
            char_end=39,
            text="quantum chromodynamics",
        ),
    ]
    embeddings = [one_hot(0), one_hot(1)]

    async with PostgresChunkStore.from_dsn(os.environ["DATABASE_URL"]) as store:
        await store.ensure_schema()
        await store.ensure_schema()
        stored = await store.save_document(doc, chunks, embeddings)
        try:
            again = await store.save_document(doc, chunks, embeddings)
            assert again.id == stored.id
            assert stored.id in {d.id for d in await store.list_documents()}
            assert await store.get_document(stored.id) == stored
            assert await store.get_document(uuid4()) is None

            vector = await store.search(
                query_text="", query_embedding=one_hot(0), mode="vector", document_ids=[stored.id]
            )
            assert vector[0].text == "cats purr softly"
            assert vector[0].filename == "integration.pdf"
            assert len(vector) == 2

            keyword = await store.search(
                query_text="chromodynamics", mode="keyword", document_ids=[stored.id]
            )
            assert [r.text for r in keyword] == ["quantum chromodynamics"]

            hybrid = await store.search(
                query_text="chromodynamics",
                query_embedding=one_hot(0),
                document_ids=[stored.id],
                source_types=["pdf"],
            )
            assert {r.text for r in hybrid} == {"cats purr softly", "quantum chromodynamics"}
            assert hybrid[0].score >= hybrid[1].score
        finally:
            assert await store.delete_document(stored.id) is True
        assert await store.delete_document(stored.id) is False
