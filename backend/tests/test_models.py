import pytest
from pydantic import ValidationError

from cited_rag.errors import CitedRagError, PdfIngestionError
from cited_rag.models import ChunkConfig, PageText, ParsedDocument, TextChunk

HASH = "a" * 64


def test_error_hierarchy() -> None:
    assert issubclass(PdfIngestionError, CitedRagError)
    assert issubclass(CitedRagError, Exception)


def test_page_text_valid_and_frozen() -> None:
    page = PageText(page_number=1, text="hi")
    with pytest.raises(ValidationError):
        page.text = "x"


def test_page_text_rejects_page_zero() -> None:
    with pytest.raises(ValidationError):
        PageText(page_number=0, text="hi")


def test_parsed_document_valid() -> None:
    doc = ParsedDocument(
        filename="a.pdf",
        content_hash=HASH,
        page_count=2,
        pages=(PageText(page_number=2, text="hi"),),
    )
    assert doc.pages[0].page_number == 2


@pytest.mark.parametrize(
    ("filename", "content_hash", "page_count"),
    [
        ("", HASH, 1),
        ("a.pdf", "a" * 63, 1),
        ("a.pdf", "A" * 64, 1),
        ("a.pdf", "g" * 64, 1),
        ("a.pdf", HASH, 0),
    ],
)
def test_parsed_document_rejects_invalid(filename: str, content_hash: str, page_count: int) -> None:
    with pytest.raises(ValidationError):
        ParsedDocument(
            filename=filename, content_hash=content_hash, page_count=page_count, pages=()
        )


def test_chunk_config_defaults() -> None:
    config = ChunkConfig()
    assert (config.chunk_size, config.chunk_overlap) == (1000, 150)


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_chunk_config_rejects_invalid(size: int, overlap: int) -> None:
    with pytest.raises(ValidationError):
        ChunkConfig(chunk_size=size, chunk_overlap=overlap)


def test_chunk_config_allows_zero_overlap() -> None:
    assert ChunkConfig(chunk_size=5, chunk_overlap=0).chunk_overlap == 0


def test_text_chunk_valid_with_defaults() -> None:
    chunk = TextChunk(source_type="note", chunk_index=0, char_start=0, char_end=2, text="hi")
    assert chunk.page_number is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_type": "web"},
        {"chunk_index": -1},
        {"page_number": 0},
        {"char_start": -1},
        {"char_end": 0},
        {"text": ""},
    ],
)
def test_text_chunk_rejects_invalid(overrides: dict[str, object]) -> None:
    fields: dict[str, object] = {
        "source_type": "pdf",
        "chunk_index": 0,
        "page_number": 1,
        "char_start": 0,
        "char_end": 2,
        "text": "hi",
    }
    fields.update(overrides)
    with pytest.raises(ValidationError):
        TextChunk(**fields)  # type: ignore[arg-type]
