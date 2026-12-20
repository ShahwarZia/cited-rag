"""Domain errors."""


class CitedRagError(Exception):
    """Base class for all cited-rag domain errors."""


class PdfIngestionError(CitedRagError):
    """Raised when a PDF cannot be ingested."""


class ProviderError(CitedRagError):
    """Raised when a model provider request fails or returns an invalid response.

    Messages never contain the upstream URL.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
