"""Domain errors."""


class CitedRagError(Exception):
    """Base class for all cited-rag domain errors."""


class PdfIngestionError(CitedRagError):
    """Raised when a PDF cannot be ingested."""
