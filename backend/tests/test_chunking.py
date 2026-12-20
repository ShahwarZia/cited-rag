import itertools
import random

import pytest

from cited_rag import ChunkConfig, PageText, ParsedDocument, TextChunk, chunk_document, chunk_page

HASH = "b" * 64


def page(text: str, number: int = 1) -> PageText:
    return PageText(page_number=number, text=text)


def run(text: str, size: int, overlap: int = 0) -> list[TextChunk]:
    chunks = chunk_page(page(text), ChunkConfig(chunk_size=size, chunk_overlap=overlap))
    check_invariants(text, chunks, size)
    return chunks


def check_invariants(text: str, chunks: list[TextChunk], size: int) -> None:
    previous_end = 0
    for index, chunk in enumerate(chunks):
        assert text[chunk.char_start : chunk.char_end] == chunk.text
        assert 0 < len(chunk.text) <= size
        assert chunk.text == chunk.text.strip()
        assert chunk.chunk_index == index
        assert chunk.char_end > previous_end
        previous_end = chunk.char_end
    if text.strip():
        assert chunks[-1].char_end == len(text.rstrip())
        covered = {i for c in chunks for i in range(c.char_start, c.char_end)}
        assert {i for i, ch in enumerate(text) if not ch.isspace()} <= covered


def texts(chunks: list[TextChunk]) -> list[str]:
    return [c.text for c in chunks]


def test_empty_and_whitespace_pages_yield_nothing() -> None:
    assert run("", 10) == []
    assert run(" \n\t \n", 10) == []


def test_short_page_is_one_trimmed_chunk() -> None:
    chunks = run("  hello world \n", 50)
    assert texts(chunks) == ["hello world"]
    assert (chunks[0].char_start, chunks[0].char_end) == (2, 13)
    assert chunks[0].source_type == "pdf"
    assert chunks[0].page_number == 1


def test_text_exactly_chunk_size_is_one_chunk() -> None:
    assert texts(run("abcde fghi", 10)) == ["abcde fghi"]


def test_paragraph_boundary_preferred() -> None:
    assert texts(run("aaa bbb\n\nccc ddd. eee\nfff", 20)) == ["aaa bbb", "ccc ddd. eee\nfff"]


def test_last_paragraph_boundary_in_window_wins() -> None:
    assert texts(run("aa\n\nbb\n\ncc dd ee ff", 12)) == ["aa\n\nbb", "cc dd ee ff"]


def test_sentence_boundary_beats_newline_and_space() -> None:
    assert texts(run("One two. Three\nfour five six", 20)) == ["One two.", "Three\nfour five six"]


@pytest.mark.parametrize("mark", [".", "?", "!"])
def test_each_sentence_terminator(mark: str) -> None:
    assert texts(run(f"Hello there{mark} More words here", 20)) == [
        f"Hello there{mark}",
        "More words here",
    ]


def test_sentence_end_before_newline() -> None:
    assert texts(run("Hello there.\nMore words here now", 20)) == [
        "Hello there.",
        "More words here now",
    ]


def test_sentence_end_whitespace_may_sit_past_the_limit() -> None:
    # "Hello you." is exactly 10 characters; its trailing space is the 11th.
    assert texts(run("Hello you. And more", 10)) == ["Hello you.", "And more"]


def test_newline_beats_space_when_no_sentence_end() -> None:
    assert texts(run("aaa bbb\nccc ddd eee", 14)) == ["aaa bbb", "ccc ddd eee"]


def test_space_boundary() -> None:
    assert texts(run("alpha beta gamma delta", 12)) == ["alpha beta", "gamma delta"]


def test_hard_cut_for_oversized_token() -> None:
    assert texts(run("abcdefghijklmnopqrstuvwxyz", 10)) == ["abcdefghij", "klmnopqrst", "uvwxyz"]


def test_hard_cut_after_short_word() -> None:
    assert texts(run("ab cdefghijklmnopq", 6)) == ["ab", "cdefgh", "ijklmn", "opq"]


def test_long_whitespace_run_is_skipped() -> None:
    chunks = run("alpha beta" + " " * 40 + "gamma", 10, overlap=5)
    assert texts(chunks) == ["alpha beta", "gamma"]


def test_overlap_starts_at_word_boundary() -> None:
    chunks = run("alpha beta gamma delta epsilon", 16, overlap=8)
    assert texts(chunks) == ["alpha beta gamma", "gamma delta", "delta epsilon"]
    assert chunks[1].char_start < chunks[0].char_end


def test_overlap_mid_token_when_no_word_start() -> None:
    chunks = run("abcdefghijklmnopqrstuvwxyz", 10, overlap=3)
    assert texts(chunks) == ["abcdefghij", "hijklmnopq", "rstuvwxyz"]
    assert chunks[1].char_start == chunks[0].char_end - 3


def test_hard_cut_falls_back_to_fresh_start_when_overlap_adds_nothing() -> None:
    # The overlap starts at "cd", but a long whitespace run then an oversized token follow.
    chunks = run("ab cd" + " " * 10 + "efghijklmnop", 6, overlap=4)
    assert texts(chunks) == ["ab cd", "efghij", "klmnop"]


def test_overlap_does_not_chop_a_single_word_heading() -> None:
    chunks = run("Abstract\n\n" + "word " * 250, 1000, overlap=150)
    assert texts(chunks)[0] == "Abstract"
    assert texts(chunks)[1].startswith("word")


def test_overlap_does_not_chop_a_short_single_word_chunk() -> None:
    assert texts(run("hello world foo", 10, overlap=8)) == ["hello", "world foo"]


def test_overlap_dropped_when_it_leaves_no_room() -> None:
    # After "aaaaaaa" the overlap window "aaaaaaa bbbbbbbb" cannot end before "bbbbbbbb".
    chunks = run("aaaaaaa bbbbbbbb", 9, overlap=8)
    assert texts(chunks) == ["aaaaaaa", "bbbbbbbb"]


def test_overlap_never_starts_before_previous_start() -> None:
    chunks = run("ab cdefghijkl", 10, overlap=9)
    assert texts(chunks) == ["ab", "cdefghijkl"]


def test_zero_overlap_chunks_are_disjoint() -> None:
    chunks = run("one two three four five six", 9)
    assert all(a.char_end <= b.char_start for a, b in itertools.pairwise(chunks))


def test_start_index_offsets_chunk_index() -> None:
    chunks = chunk_page(
        page("one two three four"), ChunkConfig(chunk_size=8, chunk_overlap=0), start_index=5
    )
    assert [c.chunk_index for c in chunks] == [5, 6, 7]


def test_document_chunks_stay_on_their_page_with_sequential_indexes() -> None:
    doc = ParsedDocument(
        filename="a.pdf",
        content_hash=HASH,
        page_count=4,
        pages=(page("one two three four", 2), page("five six seven eight", 4)),
    )
    chunks = chunk_document(doc, ChunkConfig(chunk_size=10, chunk_overlap=0))
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.page_number for c in chunks} == {2, 4}
    for number, source in ((2, doc.pages[0]), (4, doc.pages[1])):
        mine = [c for c in chunks if c.page_number == number]
        assert mine
        assert all(source.text[c.char_start : c.char_end] == c.text for c in mine)
    assert [c.page_number for c in chunks] == sorted(c.page_number or 0 for c in chunks)


def test_document_uses_default_config() -> None:
    doc = ParsedDocument(
        filename="a.pdf", content_hash=HASH, page_count=1, pages=(page("short page"),)
    )
    assert texts(chunk_document(doc)) == ["short page"]


@pytest.mark.parametrize("seed", range(30))
def test_random_degenerate_inputs_hold_invariants(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = ["a", "b", "c", " ", " ", "\n", "\n\n", ". ", "?\n", "\t"]
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
    size = rng.randint(1, 25)
    overlap = rng.randint(0, size - 1)
    run(text, size, overlap)
