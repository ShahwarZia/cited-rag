import hashlib
from pathlib import Path

import pytest
from pdf_builder import build_pdf

from cited_rag.errors import PdfIngestionError
from cited_rag.pdf import extract_pdf, extract_pdf_bytes


def test_extracts_multiple_pages() -> None:
    data = build_pdf(["Hello world\nsecond line", "Page two (with) parens \\ slash"])
    doc = extract_pdf_bytes(data, filename="a.pdf")
    assert doc.filename == "a.pdf"
    assert doc.content_hash == hashlib.sha256(data).hexdigest()
    assert doc.page_count == 2
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert doc.pages[0].text == "Hello world\nsecond line"
    assert doc.pages[1].text == "Page two (with) parens \\ slash"


def test_blank_pages_skipped_keeping_true_page_numbers() -> None:
    data = build_pdf(["", "Real text", "   ", "More text"])
    doc = extract_pdf_bytes(data, filename="a.pdf")
    assert doc.page_count == 4
    assert [p.page_number for p in doc.pages] == [2, 4]


@pytest.mark.parametrize("font_size", [12, 7])
@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        pytest.param(0.16, "Dense Passage Retrieval", id="tight-word-gap"),
        pytest.param(0.08, "DensePassageRetrieval", id="kerning"),
    ],
)
def test_word_gaps_are_judged_relative_to_font_size(
    font_size: int, gap: float, expected: str
) -> None:
    data = build_pdf(["Dense Passage Retrieval"], font_size=font_size, word_gap=gap)
    assert extract_pdf_bytes(data, filename="a.pdf").pages[0].text == expected


def test_control_and_bidi_characters_stripped() -> None:
    data = build_pdf(["ab~cd\x01ef"], unicode_map={0x7E: "\u202e", 0x01: "\x07"})
    doc = extract_pdf_bytes(data, filename="a.pdf")
    assert doc.pages[0].text == "abcdef"


def test_scanned_pdf_without_text_rejected() -> None:
    with pytest.raises(PdfIngestionError, match="no extractable text"):
        extract_pdf_bytes(build_pdf(["", ""]), filename="a.pdf")


def test_pdf_without_pages_rejected() -> None:
    with pytest.raises(PdfIngestionError):
        extract_pdf_bytes(build_pdf([]), filename="a.pdf")


def test_corrupt_bytes_rejected() -> None:
    with pytest.raises(PdfIngestionError, match="Could not read PDF file"):
        extract_pdf_bytes(b"this is not a pdf", filename="a.pdf")


def test_truncated_pdf_rejected() -> None:
    data = build_pdf(["Hello"])
    with pytest.raises(PdfIngestionError):
        extract_pdf_bytes(data[: len(data) // 2], filename="a.pdf")


def test_empty_filename_rejected() -> None:
    with pytest.raises(PdfIngestionError, match="Filename"):
        extract_pdf_bytes(build_pdf(["Hello"]), filename="")


def test_empty_bytes_rejected() -> None:
    with pytest.raises(PdfIngestionError, match="empty"):
        extract_pdf_bytes(b"", filename="a.pdf")


def test_max_bytes_enforced() -> None:
    data = build_pdf(["Hello"])
    assert extract_pdf_bytes(data, filename="a.pdf", max_bytes=len(data)).page_count == 1
    with pytest.raises(PdfIngestionError, match="byte limit"):
        extract_pdf_bytes(data, filename="a.pdf", max_bytes=len(data) - 1)


def test_max_pages_enforced() -> None:
    data = build_pdf(["one", "two", "three"])
    assert extract_pdf_bytes(data, filename="a.pdf", max_pages=3).page_count == 3
    with pytest.raises(PdfIngestionError, match="page limit"):
        extract_pdf_bytes(data, filename="a.pdf", max_pages=2)


def test_extract_pdf_from_path(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(build_pdf(["From disk"]))
    doc = extract_pdf(path)
    assert doc.filename == "doc.pdf"
    assert doc.pages[0].text == "From disk"


def test_extract_pdf_missing_file(tmp_path: Path) -> None:
    with pytest.raises(PdfIngestionError, match="not found"):
        extract_pdf(tmp_path / "missing.pdf")


def test_extract_pdf_directory(tmp_path: Path) -> None:
    with pytest.raises(PdfIngestionError, match="not found"):
        extract_pdf(tmp_path)


def test_extract_pdf_size_checked_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(build_pdf(["Hello"]))

    def fail_read(self: Path) -> bytes:
        raise AssertionError("file must not be read")

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    with pytest.raises(PdfIngestionError, match="byte limit"):
        extract_pdf(path, max_bytes=10)


def test_extract_pdf_unreadable_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "doc.pdf"
    path.write_bytes(build_pdf(["Hello"]))

    def deny_read(self: Path) -> bytes:
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    with pytest.raises(PdfIngestionError, match="Could not read"):
        extract_pdf(path)
