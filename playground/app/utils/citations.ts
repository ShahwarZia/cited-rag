import type { VerifiedCitation } from "../types/api";

/** Where a citation points: a stored document and a 1-based page. */
export interface CitationTarget {
  documentId: string;
  pageNumber: number;
}

/** Badge text such as `report.pdf, p. 3`; falls back to the source type without a filename. */
export function formatCitationLabel(citation: VerifiedCitation): string {
  const name = citation.filename ?? citation.source_type;
  return citation.page_number === null ? name : `${name}, p. ${citation.page_number}`;
}

/** The document and page to open for a citation, or null if it is not a stored document. */
export function resolveCitationTarget(citation: VerifiedCitation): CitationTarget | null {
  if (citation.document_id === null) {
    return null;
  }
  return { documentId: citation.document_id, pageNumber: citation.page_number ?? 1 };
}
