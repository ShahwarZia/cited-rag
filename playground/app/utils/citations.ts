import type { VerifiedCitation } from "../types/api";

/** Where a citation points: a stored document and a 1-based page. */
export interface CitationTarget {
  documentId: string;
  pageNumber: number;
}

/** A piece of an answer: plain text, or a claim that links to the sources supporting it. */
export type AnswerSegment =
  | { type: "text"; text: string }
  | { type: "cited"; text: string; citations: VerifiedCitation[] };

/** An answer split at its inline markers. */
export interface ParsedAnswer {
  segments: AnswerSegment[];
  /** Citations no marker refers to, e.g. when a small model leaves the markers out. */
  unreferenced: VerifiedCitation[];
}

/** One inline source marker, such as `[S1]` or `[S1, S2]`. */
const MARKER = String.raw`\[S\d+(?:\s*,\s*S\d+)*\]`;
/** Adjacent markers such as `[S1][S2]` or `[S1] [S2]`; together they cite one claim. */
const MARKER_GROUP = new RegExp(String.raw`${MARKER}(?:[ \t]*${MARKER})*`, "g");
const SOURCE_ID = /S\d+/g;
/** A line break or sentence end; the claim before a marker starts after the last one. */
const CLAIM_BOUNDARY = /\n|[.!?]\s+/g;
/** Punctuation right after a marker that still belongs to the claim before it. */
const CLAIM_END_PUNCTUATION = /^[.,!?;:]$/;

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

/** Short pill text such as `p. 15`; the full label when the citation has no page. */
export function formatPageLabel(citation: VerifiedCitation): string {
  return citation.page_number === null
    ? formatCitationLabel(citation)
    : `p. ${citation.page_number}`;
}

/** Native tooltip text: one line per citation with its label, quote and verification state. */
export function formatCitationTooltip(citations: readonly VerifiedCitation[]): string {
  return citations
    .map((citation) => {
      const note = citation.quote_verified ? "" : " (quote unverified)";
      return `[${formatCitationLabel(citation)}] “${citation.quote}”${note}`;
    })
    .join("\n");
}

/**
 * Splits an answer at its inline markers so each cited claim can link to its sources.
 *
 * A marker binds to the claim right before it: the text since the previous marker or the last
 * sentence or line break, plus one punctuation mark right after the marker. Each source ID
 * resolves to its first citation; markers that match no citation stay plain text.
 */
export function parseAnswerSegments(
  answer: string,
  citations: readonly VerifiedCitation[],
): ParsedAnswer {
  const bySourceId = new Map<string, VerifiedCitation>();
  for (const citation of citations) {
    if (!bySourceId.has(citation.source_id)) {
      bySourceId.set(citation.source_id, citation);
    }
  }
  const segments: AnswerSegment[] = [];
  const referenced = new Set<string>();
  /** Start of the answer text not emitted yet. */
  let cursor = 0;
  for (const marker of answer.matchAll(MARKER_GROUP)) {
    const cited = [...new Set(marker[0].match(SOURCE_ID))].flatMap(
      (id) => bySourceId.get(id) ?? [],
    );
    const first = cited[0];
    if (first === undefined) {
      continue;
    }
    for (const citation of cited) {
      referenced.add(citation.source_id);
    }
    const markerEnd = marker.index + marker[0].length;
    const body = answer.slice(cursor, marker.index).replace(/[ \t]+$/, "");
    const claim = body.slice(lastBoundaryEnd(body)).trimStart();
    pushText(segments, body.slice(0, body.length - claim.length));
    if (claim === "") {
      // Nothing precedes the marker to link, so the source label stands in for the claim.
      segments.push({ type: "cited", text: formatCitationLabel(first), citations: cited });
      cursor = markerEnd;
      continue;
    }
    const next = answer.charAt(markerEnd);
    const punctuation = CLAIM_END_PUNCTUATION.test(next) ? next : "";
    segments.push({ type: "cited", text: claim + punctuation, citations: cited });
    cursor = markerEnd + punctuation.length;
  }
  pushText(segments, answer.slice(cursor));
  return {
    segments,
    unreferenced: citations.filter((citation) => !referenced.has(citation.source_id)),
  };
}

/** Index just past the last sentence or line boundary in `text`, or 0 when there is none. */
function lastBoundaryEnd(text: string): number {
  let end = 0;
  for (const boundary of text.matchAll(CLAIM_BOUNDARY)) {
    end = boundary.index + boundary[0].length;
  }
  return end;
}

/** Appends plain text, skipping empty strings so no empty segments are rendered. */
function pushText(segments: AnswerSegment[], text: string): void {
  if (text !== "") {
    segments.push({ type: "text", text });
  }
}
