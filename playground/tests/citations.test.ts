import { describe, expect, it } from "vitest";

import type { VerifiedCitation } from "../app/types/api";
import {
  formatCitationLabel,
  formatCitationTooltip,
  formatPageLabel,
  parseAnswerSegments,
  resolveCitationTarget,
} from "../app/utils/citations";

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

const S1 = citation();
const S2 = citation({
  source_id: "S2",
  chunk_id: "c0ffee00-0000-4000-8000-000000000002",
  filename: "other.pdf",
  page_number: 9,
  quote: "other quote",
  quote_verified: false,
});

describe("formatPageLabel", () => {
  it("shows the page", () => {
    expect(formatPageLabel(S2)).toBe("p. 9");
  });

  it("falls back to the full label without a page", () => {
    expect(formatPageLabel(citation({ page_number: null }))).toBe("report.pdf");
  });
});

describe("formatCitationTooltip", () => {
  it("puts each citation on its own line and flags unverified quotes", () => {
    expect(formatCitationTooltip([S1, S2])).toBe(
      "[report.pdf, p. 4] “some quote”\n[other.pdf, p. 9] “other quote” (quote unverified)",
    );
  });
});

describe("parseAnswerSegments", () => {
  it("links a single cited sentence", () => {
    expect(parseAnswerSegments("The fox jumps [S1].", [S1])).toEqual({
      segments: [{ type: "cited", text: "The fox jumps.", citations: [S1] }],
      unreferenced: [],
    });
  });

  it("links only the cited sentence of a paragraph", () => {
    expect(parseAnswerSegments("Some context. The fox jumps [S1]. More.", [S1]).segments).toEqual([
      { type: "text", text: "Some context. " },
      { type: "cited", text: "The fox jumps.", citations: [S1] },
      { type: "text", text: " More." },
    ]);
  });

  it.each(["The fox jumps [S1].", "The fox jumps. [S1]"])(
    "keeps the period with the claim in %j",
    (answer) => {
      expect(parseAnswerSegments(answer, [S1]).segments).toEqual([
        { type: "cited", text: "The fox jumps.", citations: [S1] },
      ]);
    },
  );

  it.each(["[S1][S2]", "[S1] [S2]", "[S1, S2]"])("cites one claim with both sources in %s", (markers) => {
    expect(parseAnswerSegments(`Both agree ${markers}.`, [S1, S2])).toEqual({
      segments: [{ type: "cited", text: "Both agree.", citations: [S1, S2] }],
      unreferenced: [],
    });
  });

  it("lists a repeated source once", () => {
    expect(parseAnswerSegments("Twice [S1][S1].", [S1]).segments).toEqual([
      { type: "cited", text: "Twice.", citations: [S1] },
    ]);
  });

  it("splits two claims in one sentence", () => {
    expect(parseAnswerSegments("A holds [S1], and B holds [S2].", [S1, S2]).segments).toEqual([
      { type: "cited", text: "A holds,", citations: [S1] },
      { type: "text", text: " " },
      { type: "cited", text: "and B holds.", citations: [S2] },
    ]);
  });

  it("uses the source label when no claim precedes the marker", () => {
    expect(parseAnswerSegments("[S1] The fox jumps.", [S1]).segments).toEqual([
      { type: "cited", text: "report.pdf, p. 4", citations: [S1] },
      { type: "text", text: " The fox jumps." },
    ]);
  });

  it("keeps an answer without markers as text and every citation unreferenced", () => {
    expect(parseAnswerSegments("The fox jumps.", [S1, S2])).toEqual({
      segments: [{ type: "text", text: "The fox jumps." }],
      unreferenced: [S1, S2],
    });
  });

  it("leaves markers without a citation as plain text", () => {
    expect(parseAnswerSegments("Unknown [S9]. Known [S1][S9].", [S1, S2])).toEqual({
      segments: [
        { type: "text", text: "Unknown [S9]. " },
        { type: "cited", text: "Known.", citations: [S1] },
      ],
      unreferenced: [S2],
    });
  });

  it("preserves line breaks", () => {
    const answer = "Summary:\nThe fox jumps [S1].\nThe dog sleeps [S2]\nDone.";
    expect(parseAnswerSegments(answer, [S1, S2]).segments).toEqual([
      { type: "text", text: "Summary:\n" },
      { type: "cited", text: "The fox jumps.", citations: [S1] },
      { type: "text", text: "\n" },
      { type: "cited", text: "The dog sleeps", citations: [S2] },
      { type: "text", text: "\nDone." },
    ]);
  });

  it("resolves a source with several quotes to its first citation", () => {
    const secondQuote = citation({ quote: "another quote from S1" });
    expect(parseAnswerSegments("The fox jumps [S1].", [S1, secondQuote])).toEqual({
      segments: [{ type: "cited", text: "The fox jumps.", citations: [S1] }],
      unreferenced: [],
    });
  });
});
