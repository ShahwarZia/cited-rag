# cited-rag API Playground

A small Nuxt 4 app that is both a demo and a **reference client** for the cited-rag FastAPI
backend. Use it to see how any UI connects to the API: upload and view PDFs, ask questions, and
click a cited claim in the answer to jump to the page it cites.

The integration layer is framework-free. To connect your own UI (React, Svelte, plain TS…), copy
these files:

- [`app/types/api.ts`](app/types/api.ts): request and response types that mirror the backend's
  Pydantic models.
- [`app/utils/apiClient.ts`](app/utils/apiClient.ts): a `fetch` client with one method per
  endpoint and typed errors.
- [`app/utils/citations.ts`](app/utils/citations.ts) (optional): citation labels and
  `parseAnswerSegments`, which turns the answer's inline markers into clickable claims.

Everything else (`composables/`, `components/`, `pages/`) is this demo's UI.

## Run it locally

Start the backend (needs `DATABASE_URL` and a running Ollama; see the repo root README):

```bash
cd backend
uv run uvicorn cited_rag.api:app --reload
```

Then the playground, in a second terminal:

```bash
cd playground
pnpm install
pnpm dev
```

Open http://localhost:3000. The backend's default `CORS_ORIGINS` allows exactly this origin. If
you serve the playground elsewhere, add that origin to `CORS_ORIGINS`.

The playground calls the API at `http://127.0.0.1:8000`. Point it at another backend with:

```bash
NUXT_PUBLIC_API_BASE=https://rag.example.com pnpm dev
```

Interactive API docs live at `<api base>/docs`, linked from the playground's top bar.

## Endpoints

| User action | HTTP endpoint | Types (`app/types/api.ts`) | Client helper (`app/utils/apiClient.ts`) |
| --- | --- | --- | --- |
| List documents | `GET /documents` | `StoredDocument[]` | `listDocuments()` |
| Upload a PDF | `POST /documents` (multipart field `file`) → `201` | `IngestResult` | `uploadDocument(file)` |
| Render a PDF page | `GET /documents/{id}/file` → `application/pdf` | (raw bytes) | `documentFileUrl(id)`, then pass the URL to a viewer such as pdfjs |
| Ask with citations | `POST /ask` (JSON) | `AskRequest` → `AskResponse`, `VerifiedCitation` | `ask(request)` |
| Delete a document | `DELETE /documents/{id}` → `204` | (none) | `deleteDocument(id)` |

```ts
import { createCitedRagClient } from "./apiClient";

const api = createCitedRagClient("http://127.0.0.1:8000");

const { document } = await api.uploadDocument(file);
const answer = await api.ask({ question: "What is the refund policy?", mode: "hybrid" });
for (const citation of answer.citations) {
  // Open citation.document_id at citation.page_number in your viewer.
  console.log(citation.filename, citation.page_number, citation.quote);
}
const pdfUrl = api.documentFileUrl(document.id);
```

## Behaviour your UI should handle

- **Refusals:** when the retrieved sources lack evidence, `/ask` returns `grounded: false` and a
  refusal in `answer`. Show it as a refusal, not as an answer.
- **Citations:** `document_id`, `filename` and `page_number` come from the retrieved chunk, never
  from the model. `quote_verified: false` means the quote was not found verbatim in that chunk.
  `dropped_citations` counts citations removed because they matched no retrieved source.
- **Inline citations:** a grounded `answer` marks each claim with its sources, as in
  `The fee is waived [S1].` or `[S1][S2]`. Every marker matches a `source_id` in `citations`;
  the backend removes markers that match none. `parseAnswerSegments` splits the answer into plain
  and cited spans. Small models sometimes leave the markers out, so also show the `unreferenced`
  citations it returns.
- **Scoping:** set `document_ids` in `AskRequest` to search only those documents. `mode` is
  `hybrid` (default), `vector` or `keyword`.
- **Duplicates:** uploading identical bytes returns the existing document instead of a new one.
- **Size limit:** uploads are capped at 20 MB (`MAX_UPLOAD_BYTES`). The client rejects bigger
  files before sending them, and the backend answers `413`.
- **Errors:** failures return `{ "detail": "message" }` with a 4xx/5xx status. The client throws
  `ApiError` with that message and `status` (`0` when the API is unreachable). FastAPI's own
  validation errors send `detail` as an array, and the client falls back to a generic message.

## Checks

```bash
pnpm test       # Vitest unit tests, offline
pnpm typecheck  # vue-tsc, including the tests
pnpm build
```
