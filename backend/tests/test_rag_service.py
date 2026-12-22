from pathlib import Path
from uuid import uuid4

import pytest
from fakes import FakeChatModel, FakeEmbedder, FakeFileStore, FakeStore, answer_json, make_result
from pdf_builder import build_pdf

from cited_rag.errors import PdfIngestionError, ProviderError, StoreError
from cited_rag.models import ChunkConfig
from cited_rag.rag.models import RawAnswer
from cited_rag.rag.prompts import NOT_FOUND_ANSWER
from cited_rag.rag.service import RagService

pytestmark = pytest.mark.anyio


def _service(
    store: FakeStore | None = None,
    chat: FakeChatModel | None = None,
    *,
    chunk_config: ChunkConfig | None = None,
    max_context_chars: int = 12_000,
    file_store: FakeFileStore | None = None,
) -> tuple[RagService, FakeStore, FakeEmbedder, FakeChatModel]:
    store = store or FakeStore()
    embedder = FakeEmbedder()
    chat = chat or FakeChatModel()
    service = RagService(
        store,
        embedder,
        chat,
        chunk_config=chunk_config,
        max_context_chars=max_context_chars,
        file_store=file_store,
    )
    return service, store, embedder, chat


async def test_ingest_bytes_extracts_chunks_embeds_and_saves() -> None:
    service, store, embedder, _ = _service(chunk_config=ChunkConfig(chunk_size=20, chunk_overlap=0))
    data = build_pdf(["First page has some words.", "Second page text."])
    result = await service.ingest_bytes(data, filename="doc.pdf")
    [(doc, chunks, embeddings)] = store.saved
    assert doc.filename == "doc.pdf"
    assert len(chunks) > 2
    assert embedder.documents == [[c.text for c in chunks]]
    assert len(embeddings) == len(chunks)
    assert result.chunk_count == len(chunks)
    assert result.document == store.documents[result.document.id]


async def test_ingest_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_bytes(build_pdf(["Hello file"]))
    service, store, _, _ = _service()
    result = await service.ingest_file(path)
    assert result.document.filename == "notes.pdf"
    assert result.chunk_count == 1
    assert store.saved[0][1][0].text == "Hello file"


async def test_ingest_bytes_stores_the_original_pdf() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    data = build_pdf(["Keep my bytes"])
    result = await service.ingest_bytes(data, filename="keep.pdf")
    assert files.files == {result.document.id: data}


async def test_ingest_file_stores_the_original_pdf(tmp_path: Path) -> None:
    files = FakeFileStore()
    path = tmp_path / "notes.pdf"
    data = build_pdf(["Keep my file"])
    path.write_bytes(data)
    service, _, _, _ = _service(file_store=files)
    result = await service.ingest_file(path)
    assert files.files == {result.document.id: data}


async def test_ingest_without_file_store_stores_no_file(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_bytes(build_pdf(["No file store"]))
    service, store, _, _ = _service()
    await service.ingest_bytes(build_pdf(["Bytes"]), filename="a.pdf")
    await service.ingest_file(path)
    assert len(store.saved) == 2


async def test_failed_ingest_stores_no_file() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    with pytest.raises(PdfIngestionError):
        await service.ingest_bytes(b"not a pdf", filename="x.pdf")
    assert files.files == {}


async def test_ingest_propagates_file_store_errors() -> None:
    files = FakeFileStore()
    files.error = StoreError("File storage operation failed")
    service, _, _, _ = _service(file_store=files)
    with pytest.raises(StoreError):
        await service.ingest_bytes(build_pdf(["Text"]), filename="a.pdf")


async def test_ingest_bad_pdf_raises_domain_error() -> None:
    service, store, _, _ = _service()
    with pytest.raises(PdfIngestionError):
        await service.ingest_bytes(b"not a pdf", filename="x.pdf")
    assert store.saved == []


async def test_list_and_delete_documents() -> None:
    service, _, _, _ = _service()
    ingested = await service.ingest_bytes(build_pdf(["Text"]), filename="a.pdf")
    assert await service.list_documents() == [ingested.document]
    assert await service.delete_document(ingested.document.id) is True
    assert await service.delete_document(ingested.document.id) is False
    assert await service.list_documents() == []


async def test_delete_document_removes_the_stored_file_only_when_it_existed() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    kept = await service.ingest_bytes(build_pdf(["Kept"]), filename="kept.pdf")
    gone = await service.ingest_bytes(build_pdf(["Gone"]), filename="gone.pdf")
    assert await service.delete_document(gone.document.id) is True
    assert set(files.files) == {kept.document.id}
    # An unknown id must not touch the file store, even if a stray file exists under it.
    stray = uuid4()
    files.files[stray] = b"stray"
    assert await service.delete_document(stray) is False
    assert stray in files.files


async def test_delete_document_without_file_store() -> None:
    service, _, _, _ = _service()
    ingested = await service.ingest_bytes(build_pdf(["Text"]), filename="a.pdf")
    assert await service.delete_document(ingested.document.id) is True


async def test_get_document_file_returns_document_and_bytes() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    data = build_pdf(["Serve me"])
    ingested = await service.ingest_bytes(data, filename="serve.pdf")
    assert await service.get_document_file(ingested.document.id) == (ingested.document, data)


async def test_get_document_file_missing_document_returns_none() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    files.files[(missing := uuid4())] = b"orphan file"
    assert await service.get_document_file(missing) is None


async def test_get_document_file_missing_file_returns_none() -> None:
    files = FakeFileStore()
    service, _, _, _ = _service(file_store=files)
    ingested = await service.ingest_bytes(build_pdf(["Text"]), filename="a.pdf")
    files.files.clear()
    assert await service.get_document_file(ingested.document.id) is None


async def test_get_document_file_without_file_store_returns_none() -> None:
    service, _, _, _ = _service()
    ingested = await service.ingest_bytes(build_pdf(["Text"]), filename="a.pdf")
    assert await service.get_document_file(ingested.document.id) is None


async def test_retrieve_returns_results_without_asking_the_model() -> None:
    results = [make_result("best"), make_result("second"), make_result("third")]
    service, store, embedder, chat = _service(FakeStore(results))
    doc_id = uuid4()
    retrieved = await service.retrieve(
        "Capital of France?",
        mode="vector",
        top_k=2,
        document_ids=[doc_id],
        source_types=["pdf"],
        rrf_k=10,
    )
    assert retrieved == results[:2]
    assert embedder.queries == ["Capital of France?"]
    assert store.searches == [
        {
            "query_text": "Capital of France?",
            "query_embedding": [0.3, 0.2, 0.1],
            "mode": "vector",
            "top_k": 2,
            "document_ids": [doc_id],
            "source_types": ["pdf"],
            "rrf_k": 10,
        }
    ]
    assert chat.calls == []


async def test_retrieve_keyword_mode_skips_query_embedding() -> None:
    service, store, embedder, _ = _service(FakeStore([make_result("alpha beta")]))
    await service.retrieve("alpha?", mode="keyword")
    assert embedder.queries == []
    assert store.searches[0]["query_embedding"] is None


@pytest.mark.parametrize(
    ("question", "top_k", "rrf_k", "match"),
    [(" \n", 5, 60, "question"), ("q", 0, 60, "top_k"), ("q", 5, 0, "rrf_k")],
)
async def test_retrieve_validates_arguments(
    question: str, top_k: int, rrf_k: int, match: str
) -> None:
    service, store, embedder, _ = _service()
    with pytest.raises(ValueError, match=match):
        await service.retrieve(question, top_k=top_k, rrf_k=rrf_k)
    assert embedder.queries == []
    assert store.searches == []


async def test_ask_grounded_answer() -> None:
    chunk = make_result("Paris is the capital of France.", filename="geo.pdf", page_number=2)
    chat = FakeChatModel(answer_json(True, "Paris.", [("S1", "capital of France")]), model="qwen")
    service, store, embedder, _ = _service(FakeStore([chunk]), chat)
    doc_id = uuid4()
    response = await service.ask(
        "Capital of France?", top_k=3, document_ids=[doc_id], source_types=["pdf"], rrf_k=10
    )
    assert response.grounded
    assert response.answer == "Paris."
    assert response.model == "qwen"
    assert response.retrieved_count == 1
    assert response.citations[0].quote_verified
    assert response.citations[0].filename == "geo.pdf"
    assert embedder.queries == ["Capital of France?"]
    assert store.searches == [
        {
            "query_text": "Capital of France?",
            "query_embedding": [0.3, 0.2, 0.1],
            "mode": "hybrid",
            "top_k": 3,
            "document_ids": [doc_id],
            "source_types": ["pdf"],
            "rrf_k": 10,
        }
    ]
    [call] = chat.calls
    assert call["response_schema"] == RawAnswer.model_json_schema()
    assert call["temperature"] == 0.0
    assert "Paris is the capital" in call["messages"][1].content


async def test_ask_keyword_mode_skips_query_embedding() -> None:
    chat = FakeChatModel(answer_json(True, "Yes", [("S1", "alpha")]))
    service, store, embedder, _ = _service(FakeStore([make_result("alpha beta")]), chat)
    response = await service.ask("alpha?", mode="keyword")
    assert response.mode == "keyword"
    assert embedder.queries == []
    assert store.searches[0]["query_embedding"] is None


async def test_ask_empty_retrieval_short_circuits() -> None:
    service, _, _, chat = _service()
    response = await service.ask("Anything?", mode="vector")
    assert chat.calls == []
    assert response.model_dump() == {
        "grounded": False,
        "answer": NOT_FOUND_ANSWER,
        "citations": [],
        "dropped_citations": 0,
        "mode": "vector",
        "retrieved_count": 0,
        "model": None,
    }


async def test_ask_invented_citation_forces_refusal() -> None:
    chat = FakeChatModel(answer_json(True, "Invented", [("S5", "nothing")]))
    service, _, _, _ = _service(FakeStore([make_result("real text")]), chat)
    response = await service.ask("q?")
    assert not response.grounded
    assert response.answer == NOT_FOUND_ANSWER
    assert response.dropped_citations == 1
    assert response.model == "fake-model"


async def test_ask_context_respects_budget() -> None:
    results = [make_result("a" * 300), make_result("b" * 300)]
    chat = FakeChatModel(answer_json(True, "B", [("S2", "bbb")]))
    service, _, _, _ = _service(FakeStore(results), chat, max_context_chars=400)
    response = await service.ask("q?")
    assert "b" * 10 not in chat.calls[0]["messages"][1].content
    assert response.retrieved_count == 2
    assert not response.grounded
    assert response.dropped_citations == 1


async def test_ask_invalid_model_output_raises_provider_error() -> None:
    service, _, _, _ = _service(FakeStore([make_result("x")]), FakeChatModel("oops"))
    with pytest.raises(ProviderError):
        await service.ask("q?")


@pytest.mark.parametrize(
    ("question", "top_k", "rrf_k", "match"),
    [(" \n", 5, 60, "question"), ("q", 0, 60, "top_k"), ("q", 5, 0, "rrf_k")],
)
async def test_ask_validates_arguments(question: str, top_k: int, rrf_k: int, match: str) -> None:
    service, store, _, _ = _service()
    with pytest.raises(ValueError, match=match):
        await service.ask(question, top_k=top_k, rrf_k=rrf_k)
    assert store.searches == []


def test_rejects_non_positive_context_budget() -> None:
    with pytest.raises(ValueError, match="max_context_chars"):
        _service(max_context_chars=0)
