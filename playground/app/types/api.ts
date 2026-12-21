/**
 * Wire types for the cited-rag HTTP API.
 *
 * Framework-free: copy this file into any TypeScript client. Each type mirrors a Pydantic model
 * in `backend/src/cited_rag/`; UUIDs and datetimes arrive as JSON strings.
 */

/** Where a chunk came from. Mirrors `SourceType` in `models.py`. */
export type SourceType = "pdf" | "note" | "branch_summary";

/**
 * How chunks are retrieved. Mirrors `SearchMode` in `store/base.py`.
 * - `hybrid`: vector and keyword results fused with reciprocal rank fusion (the default).
 * - `vector`: embedding similarity only.
 * - `keyword`: Postgres full-text search only; the question is not embedded.
 */
export type SearchMode = "hybrid" | "vector" | "keyword";

/** A persisted document. Mirrors `StoredDocument` in `store/base.py`. */
export interface StoredDocument {
  /** Document UUID; use it in `/documents/{id}` paths. */
  id: string;
  /** Base name of the uploaded file. */
  filename: string;
  /** SHA-256 of the PDF bytes; uploading identical bytes returns the existing document. */
  content_hash: string;
  page_count: number;
  /** ISO 8601 timestamp. */
  created_at: string;
}

/** Response of `POST /documents`. Mirrors `IngestResult` in `rag/models.py`. */
export interface IngestResult {
  document: StoredDocument;
  /** How many chunks the document was split into. */
  chunk_count: number;
}

/**
 * A citation backing an answer. Mirrors `VerifiedCitation` in `rag/models.py`.
 * Location fields come from the retrieved chunk, never from the model.
 */
export interface VerifiedCitation {
  /** Label the model used in its answer, e.g. "S1". */
  source_id: string;
  chunk_id: string;
  /** Null for sources that are not stored documents. */
  document_id: string | null;
  filename: string | null;
  source_type: SourceType;
  /** 1-based page number, or null when the source has no pages. */
  page_number: number | null;
  /** Character offsets of the chunk within its page text. */
  char_start: number;
  char_end: number;
  /** The supporting quote the model gave. */
  quote: string;
  /** Whether the quote was found verbatim (after normalization) in the cited chunk. */
  quote_verified: boolean;
}

/**
 * Body of `POST /ask`. Mirrors `AskRequest` in `api.py`.
 * The backend rejects unknown fields, so send only these.
 */
export interface AskRequest {
  /** Must not be blank. */
  question: string;
  /** Defaults to "hybrid". */
  mode?: SearchMode;
  /** Chunks to retrieve, 1 to 50. Defaults to 5. */
  top_k?: number;
  /** Restrict retrieval to these documents. Null or omitted searches all of them. */
  document_ids?: string[] | null;
  /** Restrict retrieval to these source types. */
  source_types?: SourceType[] | null;
  /** Reciprocal rank fusion constant for hybrid mode, at least 1. Defaults to 60. */
  rrf_k?: number;
}

/** Response of `POST /ask`. Mirrors `AskResponse` in `rag/models.py`. */
export interface AskResponse {
  /** False when the retrieved sources lack the evidence; `answer` is then a refusal. */
  grounded: boolean;
  answer: string;
  citations: VerifiedCitation[];
  /** Citations the model invented or that failed verification, and were removed. */
  dropped_citations: number;
  mode: SearchMode;
  /** How many chunks retrieval returned. */
  retrieved_count: number;
  /** Chat model that produced the answer; null when nothing was retrieved. */
  model: string | null;
}

/**
 * Error body for every 4xx/5xx the backend raises itself, e.g. `{ "detail": "Document not found" }`.
 * FastAPI's own request validation errors (422 for a malformed body or a bad UUID) send
 * `detail` as an array of issues instead, so treat anything other than a string as generic.
 */
export interface ApiErrorResponse {
  detail: string;
}
