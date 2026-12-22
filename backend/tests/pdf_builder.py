"""Minimal pure-Python PDF 1.4 writer for tests."""

from collections.abc import Mapping, Sequence


def _escape(text: str) -> bytes:
    raw = text.encode("latin-1")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _to_unicode_cmap(mapping: Mapping[int, str]) -> bytes:
    entries = "\n".join(
        f"<{code:02X}> <{''.join(f'{ord(ch):04X}' for ch in value)}>"
        for code, value in mapping.items()
    )
    return (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
        "1 begincodespacerange <00> <FF> endcodespacerange\n"
        f"{len(mapping)} beginbfchar\n{entries}\nendbfchar\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end"
    ).encode("ascii")


def _stream(body: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream"


def _show_line(line: str, word_gap: float | None) -> str:
    if word_gap is None:
        return f"({_escape(line).decode('latin-1')}) Tj"
    words = (f"({_escape(word).decode('latin-1')})" for word in line.split(" "))
    move = f" {-1000 * word_gap:g} "  # TJ offsets are thousandths of the font size, to the left
    return f"[{move.join(words)}] TJ"


def _page_content(text: str, font_size: int, word_gap: float | None) -> bytes:
    if not text:
        return b""
    ops = ["BT", f"/F1 {font_size} Tf", "14 TL", "72 720 Td"]
    for line in text.split("\n"):
        ops.append(_show_line(line, word_gap))
        ops.append("T*")
    ops.append("ET")
    return "\n".join(ops).encode("latin-1")


def build_pdf(
    pages: Sequence[str],
    *,
    unicode_map: Mapping[int, str] | None = None,
    font_size: int = 12,
    word_gap: float | None = None,
) -> bytes:
    """Build a PDF with one page per string; lines are separated by newlines.

    ``unicode_map`` maps single-byte character codes to the text extraction should report,
    which lets tests embed characters Helvetica cannot encode directly.

    ``word_gap`` replaces every space with a gap of that share of the font size, because LaTeX
    PDFs hold gaps instead of space characters.
    """
    objects: list[bytes] = []  # object n is objects[n - 1]
    page_ids = [5 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding"
    font += b" /ToUnicode 4 0 R >>" if unicode_map else b" >>"
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(font)
    objects.append(_stream(_to_unicode_cmap(unicode_map or {0: "\x00"})))
    for i, text in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        objects.append(_stream(_page_content(text, font_size, word_gap)))

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref_at,
    )
    return bytes(out)
