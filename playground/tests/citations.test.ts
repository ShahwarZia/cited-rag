import { describe, expect, it } from "vitest";

import type { VerifiedCitation } from "../app/types/api";
import { formatCitationLabel, resolveCitationTarget } from "../app/utils/citations";

function citation(overrides: Partial<VerifiedCitation> = {}): VerifiedCitation {
  return {
    source_id: "S1",
    chunk_id: "c0ffee00-0000-4000-8000-000000000001",
    document_id: "d0c00000-0000-4000-8000-000000000001",
    filename: "report.pdf",
    source_type: "pdf",
    page_number: 4,
    char_start: 0,
    char_end: 10,
    quote: "some quote",
    quote_verified: true,
    ...overrides,
  };
}

describe("formatCitationLabel", () => {
  it("shows filename and page", () => {
    expect(formatCitationLabel(citation())).toBe("report.pdf, p. 4");
  });

  it("omits the page when there is none", () => {
    expect(formatCitationLabel(citation({ page_number: null }))).toBe("report.pdf");
  });

  it("falls back to the source type without a filename", () => {
    expect(formatCitationLabel(citation({ filename: null, source_type: "note" }))).toBe("note, p. 4");
    expect(
      formatCitationLabel(
        citation({ filename: null, source_type: "branch_summary", page_number: null }),
      ),
    ).toBe("branch_summary");
  });
});

describe("resolveCitationTarget", () => {
  it("targets the cited document and page", () => {
    expect(resolveCitationTarget(citation())).toEqual({
      documentId: "d0c00000-0000-4000-8000-000000000001",
      pageNumber: 4,
    });
  });

  it("defaults to page 1 when the citation has no page", () => {
    expect(resolveCitationTarget(citation({ page_number: null }))?.pageNumber).toBe(1);
  });

  it("returns null when the citation is not a stored document", () => {
    expect(resolveCitationTarget(citation({ document_id: null }))).toBeNull();
  });
});
