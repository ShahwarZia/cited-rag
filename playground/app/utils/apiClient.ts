/**
 * Reference client for the cited-rag HTTP API.
 *
 * Framework-free (plain `fetch`, no Nuxt or Vue globals): copy it together with
 * `app/types/api.ts` into any TypeScript UI.
 */
import type { AskRequest, AskResponse, IngestResult, StoredDocument } from "../types/api";

/** Upload size limit; mirrors `DEFAULT_MAX_BYTES` in `backend/src/cited_rag/pdf.py`. */
export const MAX_UPLOAD_BYTES = 20_000_000;

/** A failed API call. `status` is the HTTP status, or 0 when the API could not be reached. */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export interface CitedRagClient {
  /** `GET /documents`: all documents, newest first. */
  listDocuments(): Promise<StoredDocument[]>;
  /** `POST /documents`: upload and ingest a PDF. Identical bytes return the existing document. */
  uploadDocument(file: File): Promise<IngestResult>;
  /** `DELETE /documents/{id}`: delete a document, its chunks and its stored file. */
  deleteDocument(documentId: string): Promise<void>;
  /** URL of `GET /documents/{id}/file`, the original PDF; hand it to a viewer such as pdfjs. */
  documentFileUrl(documentId: string): string;
  /** `POST /ask`: answer a question with verified citations, or refuse. */
  ask(request: AskRequest): Promise<AskResponse>;
}

/**
 * Create a client for the API at `apiBase`, e.g. `http://127.0.0.1:8000`.
 * Pass `fetchImpl` to use a custom fetch, such as a fake in tests.
 */
export function createCitedRagClient(
  apiBase: string,
  // Wrapped so the global fetch is looked up per call and never invoked with a foreign `this`.
  fetchImpl: typeof fetch = (input, init) => fetch(input, init),
): CitedRagClient {
  const base = apiBase.replace(/\/+$/, "");

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
      response = await fetchImpl(`${base}${path}`, init);
    } catch {
      throw new ApiError("Could not reach the cited-rag API", 0);
    }
    if (!response.ok) {
      throw new ApiError(await errorMessage(response), response.status);
    }
    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  }

  function documentPath(documentId: string): string {
    return `/documents/${encodeURIComponent(documentId)}`;
  }

  return {
    listDocuments: () => request<StoredDocument[]>("/documents"),

    uploadDocument(file) {
      // Fail fast instead of sending up to 20 MB only for the backend to answer 413.
      if (file.size > MAX_UPLOAD_BYTES) {
        return Promise.reject(
          new ApiError(`PDF file exceeds the ${MAX_UPLOAD_BYTES} byte limit`, 413),
        );
      }
      const body = new FormData();
      body.append("file", file, file.name);
      // No Content-Type header: fetch sets multipart/form-data with its boundary.
      return request<IngestResult>("/documents", { method: "POST", body });
    },

    deleteDocument: (documentId) =>
      request<void>(documentPath(documentId), { method: "DELETE" }),

    documentFileUrl: (documentId) => `${base}${documentPath(documentId)}/file`,

    ask: (body) =>
      request<AskResponse>("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
  };
}

/** Use the backend's `{ detail }` message when it is a string; otherwise a generic one. */
async function errorMessage(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (isRecord(body) && typeof body.detail === "string" && body.detail) {
      return body.detail;
    }
  } catch {
    // Not JSON (e.g. a proxy error page): fall through to the generic message.
  }
  return `Request failed with status ${response.status}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
