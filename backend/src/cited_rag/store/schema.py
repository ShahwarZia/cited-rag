"""Access to the versioned SQL schema files."""

from importlib import resources


def load_init_sql() -> str:
    """Return the idempotent initial schema DDL."""
    return (resources.files("cited_rag.store") / "sql" / "001_init.sql").read_text(encoding="utf-8")
