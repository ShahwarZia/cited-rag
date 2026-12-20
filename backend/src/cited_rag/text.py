"""Text sanitization."""

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(raw: str) -> str:
    """Normalize newlines and strip control and Unicode format characters."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
