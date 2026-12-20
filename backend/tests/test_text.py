import pytest

from cited_rag.text import clean_text


def test_normalizes_newlines() -> None:
    assert clean_text("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_keeps_newline_and_tab() -> None:
    assert clean_text("a\tb\nc") == "a\tb\nc"


@pytest.mark.parametrize("char", ["\x00", "\x07", "\x08", "\x0b", "\x0c", "\x1b", "\x1f", "\x7f"])
def test_strips_ascii_control_characters(char: str) -> None:
    assert clean_text(f"a{char}b") == "ab"


@pytest.mark.parametrize("char", ["\u202e", "\u200b", "\u200f", "\u2066", "\ufeff", "\u00ad"])
def test_strips_format_and_bidi_characters(char: str) -> None:
    assert clean_text(f"a{char}b") == "ab"


def test_leaves_ordinary_unicode() -> None:
    assert clean_text("café – 日本語") == "café – 日本語"


def test_empty() -> None:
    assert clean_text("") == ""
