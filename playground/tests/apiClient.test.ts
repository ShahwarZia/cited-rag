import { describe, expect, it, vi } from "vitest";

import type { AskResponse, IngestResult, StoredDocument } from "../app/types/api";
import { ApiError, MAX_UPLOAD_BYTES, createCitedRagClient } from "../app/utils/apiClient";

const BASE = "http://api.test";
const DOC: StoredDocument = {
  id: "0b6f9c1e-6c3f-4a4e-9a51-1f8f2b0c9d11",
  filename: "report.pdf",
  content_hash: "a".repeat(64),
  page_count: 3,
  created_at: "2026-12-21T10:00:00Z",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** A fake fetch that records its calls and answers with `response`. */
function fakeFetch(response: Response | (() => Promise<Response>)) {
  return vi.fn<typeof fetch>(async () =>
    typeof response === "function" ? response() : response,
  );
}

function pdfFile(size: number, name = "upload.pdf"): File {
  return new File([new Uint8Array(size)], name, { type: "application/pdf" });
}

describe("createCitedRagClient", () => {
  it("lists documents with GET /documents", async () => {
    const fetchImpl = fakeFetch(jsonResponse([DOC]));
    const client = createCitedRagClient(BASE, fetchImpl);

    await expect(client.listDocuments()).resolves.toEqual([DOC]);
    expect(fetchImpl).toHaveBeenCalledWith(`${BASE}/documents`, undefined);
  });

  it("strips trailing slashes from the base URL", async () => {
    const fetchImpl = fakeFetch(jsonResponse([]));
    const client = createCitedRagClient(`${BASE}///`, fetchImpl);

    await client.listDocuments();
    expect(fetchImpl.mock.calls[0]?.[0]).toBe(`${BASE}/documents`);
    expect(client.documentFileUrl(DOC.id)).toBe(`${BASE}/documents/${DOC.id}/file`);
  });

  it("uploads a PDF as multipart form data with POST /documents", async () => {
    const result: IngestResult = { document: DOC, chunk_count: 7 };
    const fetchImpl = fakeFetch(jsonResponse(result, 201));
    const client = createCitedRagClient(BASE, fetchImpl);
    const file = pdfFile(10, "report.pdf");

    await expect(client.uploadDocument(file)).resolves.toEqual(result);
    const [url, init] = fetchImpl.mock.calls[0] ?? [];
    expect(url).toBe(`${BASE}/documents`);
    expect(init?.method).toBe("POST");
    expect(init?.headers).toBeUndefined();
    const body = init?.body;
    expect(body).toBeInstanceOf(FormData);
    const sent = (body as FormData).get("file");
    expect(sent).toBeInstanceOf(File);
    expect((sent as File).name).toBe("report.pdf");
    expect((sent as File).size).toBe(10);
  });

  it("accepts a file of exactly MAX_UPLOAD_BYTES", async () => {
    const fetchImpl = fakeFetch(jsonResponse({ document: DOC, chunk_count: 1 }, 201));
    const client = createCitedRagClient(BASE, fetchImpl);

    await client.uploadDocument(pdfFile(MAX_UPLOAD_BYTES));
    expect(fetchImpl).toHaveBeenCalledOnce();
  });

  it("rejects an oversized PDF without sending it", async () => {
    const fetchImpl = fakeFetch(jsonResponse({}));
    const client = createCitedRagClient(BASE, fetchImpl);

    const error = await client.uploadDocument(pdfFile(MAX_UPLOAD_BYTES + 1)).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      status: 413,
      message: `PDF file exceeds the ${MAX_UPLOAD_BYTES} byte limit`,
    });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("deletes a document with DELETE /documents/{id} and handles 204", async () => {
    const fetchImpl = fakeFetch(new Response(null, { status: 204 }));
    const client = createCitedRagClient(BASE, fetchImpl);

    await expect(client.deleteDocument(DOC.id)).resolves.toBeUndefined();
    expect(fetchImpl).toHaveBeenCalledWith(`${BASE}/documents/${DOC.id}`, { method: "DELETE" });
  });

  it("encodes document ids in paths and file URLs", async () => {
    const fetchImpl = fakeFetch(new Response(null, { status: 204 }));
    const client = createCitedRagClient(BASE, fetchImpl);

    await client.deleteDocument("a/b?c");
    expect(fetchImpl.mock.calls[0]?.[0]).toBe(`${BASE}/documents/a%2Fb%3Fc`);
    expect(client.documentFileUrl("a/b?c")).toBe(`${BASE}/documents/a%2Fb%3Fc/file`);
  });

  it("asks with POST /ask and a JSON body", async () => {
    const answer: AskResponse = {
      grounded: true,
      answer: "Yes.",
      citations: [],
      dropped_citations: 0,
      mode: "keyword",
      retrieved_count: 2,
      model: "qwen",
    };
    const fetchImpl = fakeFetch(jsonResponse(answer));
    const client = createCitedRagClient(BASE, fetchImpl);
    const request = { question: "Why?", mode: "keyword" as const, document_ids: [DOC.id] };

    await expect(client.ask(request)).resolves.toEqual(answer);
    expect(fetchImpl).toHaveBeenCalledWith(`${BASE}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
  });

  it("maps a FastAPI { detail } error to ApiError", async () => {
    const fetchImpl = fakeFetch(jsonResponse({ detail: "Document not found" }, 404));
    const client = createCitedRagClient(BASE, fetchImpl);

    const error = await client.deleteDocument(DOC.id).catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404, message: "Document not found" });
  });

  it.each([
    ["an array detail (FastAPI validation)", jsonResponse({ detail: [{ loc: ["body"] }] }, 422), 422],
    ["an empty detail", jsonResponse({ detail: "" }, 400), 400],
    ["a JSON body without detail", jsonResponse(["unexpected"], 500), 500],
    ["a non-JSON body", new Response("<html>Bad Gateway</html>", { status: 502 }), 502],
  ])("falls back to a generic message for %s", async (_label, response, status) => {
    const client = createCitedRagClient(BASE, fakeFetch(response));

    const error = await client.listDocuments().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status, message: `Request failed with status ${status}` });
  });

  it("maps a network failure to ApiError with status 0", async () => {
    const fetchImpl = fakeFetch(() => Promise.reject(new TypeError("Failed to fetch")));
    const client = createCitedRagClient(BASE, fetchImpl);

    const error = await client.listDocuments().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 0, message: "Could not reach the cited-rag API" });
  });

  it("uses the global fetch by default", async () => {
    const globalFetch = vi.fn<typeof fetch>(async () => jsonResponse([DOC]));
    vi.stubGlobal("fetch", globalFetch);
    try {
      await expect(createCitedRagClient(BASE).listDocuments()).resolves.toEqual([DOC]);
      expect(globalFetch).toHaveBeenCalledOnce();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
