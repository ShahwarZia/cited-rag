import { describe, expect, it, vi } from "vitest";

import { useCitedRag } from "../app/composables/useCitedRag";
import type { AskRequest, AskResponse, StoredDocument, VerifiedCitation } from "../app/types/api";
import { ApiError, type CitedRagClient } from "../app/utils/apiClient";

function doc(id: string, filename = `${id}.pdf`): StoredDocument {
  return {
    id,
    filename,
    content_hash: id.padEnd(64, "0"),
    page_count: 5,
    created_at: "2026-12-21T10:00:00Z",
  };
}

const ANSWER: AskResponse = {
  grounded: true,
  answer: "Because.",
  citations: [],
  dropped_citations: 0,
  mode: "hybrid",
  retrieved_count: 1,
  model: "fake-model",
};

function citation(documentId: string | null, pageNumber: number | null): VerifiedCitation {
  return {
    source_id: "S1",
    chunk_id: "c1",
    document_id: documentId,
    filename: "b.pdf",
    source_type: "pdf",
    page_number: pageNumber,
    char_start: 0,
    char_end: 4,
    quote: "text",
    quote_verified: true,
  };
}

/** In-memory client: `docs` is the server's document list; calls are recorded by vi.fn. */
function fakeClient(initial: StoredDocument[] = []) {
  const docs = [...initial];
  const client = {
    listDocuments: vi.fn(async () => [...docs]),
    uploadDocument: vi.fn(async (file: File) => {
      const stored = doc(`new-${file.name}`, file.name);
      docs.unshift(stored);
      return { document: stored, chunk_count: 3 };
    }),
    deleteDocument: vi.fn(async (documentId: string) => {
      const index = docs.findIndex((d) => d.id === documentId);
      if (index === -1) {
        throw new ApiError("Document not found", 404);
      }
      docs.splice(index, 1);
    }),
    documentFileUrl: vi.fn((documentId: string) => `http://api.test/documents/${documentId}/file`),
    ask: vi.fn(async (_request: AskRequest) => ANSWER),
  } satisfies CitedRagClient;
  return { client, docs };
}

async function loaded(initial: StoredDocument[]) {
  const fake = fakeClient(initial);
  const rag = useCitedRag(fake.client);
  await rag.refreshDocuments();
  return { ...fake, rag };
}

describe("useCitedRag", () => {
  it("starts empty with hybrid mode and no scoping", () => {
    const rag = useCitedRag(fakeClient().client);
    expect(rag.documents.value).toEqual([]);
    expect(rag.activeDocumentId.value).toBeNull();
    expect(rag.activeFileUrl.value).toBeNull();
    expect(rag.searchMode.value).toBe("hybrid");
    expect(rag.scopeToActiveDoc.value).toBe(false);
    expect(rag.history.value).toEqual([]);
  });

  it("refresh loads documents and selects the first one", async () => {
    const { rag } = await loaded([doc("a"), doc("b")]);
    expect(rag.documents.value.map((d) => d.id)).toEqual(["a", "b"]);
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.activePage.value).toBe(1);
    expect(rag.activeFileUrl.value).toBe("http://api.test/documents/a/file");
    expect(rag.loading.value).toBe(false);
  });

  it("refresh keeps a selection that still exists and replaces one that does not", async () => {
    const { rag, docs } = await loaded([doc("a"), doc("b")]);
    rag.selectDocument("b", 4);
    await rag.refreshDocuments();
    expect(rag.activeDocumentId.value).toBe("b");
    expect(rag.activePage.value).toBe(4);

    docs.splice(1, 1);
    await rag.refreshDocuments();
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.activePage.value).toBe(1);
  });

  it("refresh reports API errors in the banner", async () => {
    const { client } = fakeClient();
    client.listDocuments.mockRejectedValueOnce(new ApiError("Storage service error", 503));
    const rag = useCitedRag(client);
    await rag.refreshDocuments();
    expect(rag.error.value).toBe("Storage service error");
    expect(rag.loading.value).toBe(false);
    rag.clearError();
    expect(rag.error.value).toBeNull();
  });

  it("does not expose unexpected errors", async () => {
    const { client } = fakeClient();
    client.listDocuments.mockRejectedValueOnce(new Error("secret internals"));
    const rag = useCitedRag(client);
    await rag.refreshDocuments();
    expect(rag.error.value).toBe("Something went wrong");
  });

  it("upload refreshes the list and selects the new document", async () => {
    const { rag, client } = await loaded([doc("a")]);
    rag.selectDocument("a", 3);
    await rag.uploadPdf(new File(["%PDF"], "new.pdf"));
    expect(client.uploadDocument).toHaveBeenCalledOnce();
    expect(rag.documents.value.map((d) => d.id)).toEqual(["new-new.pdf", "a"]);
    expect(rag.activeDocumentId.value).toBe("new-new.pdf");
    expect(rag.activePage.value).toBe(1);
    expect(rag.uploading.value).toBe(false);
  });

  it("upload failure keeps the selection and shows the error", async () => {
    const { rag, client } = await loaded([doc("a")]);
    client.uploadDocument.mockRejectedValueOnce(new ApiError("PDF has no pages", 400));
    await rag.uploadPdf(new File(["x"], "bad.pdf"));
    expect(rag.error.value).toBe("PDF has no pages");
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.uploading.value).toBe(false);
  });

  it("deleting the active document selects the one that takes its place", async () => {
    const { rag } = await loaded([doc("a"), doc("b"), doc("c")]);
    rag.selectDocument("b");
    await rag.removeDocument("b");
    expect(rag.documents.value.map((d) => d.id)).toEqual(["a", "c"]);
    expect(rag.activeDocumentId.value).toBe("c");
  });

  it("deleting the last document in the list selects the new last one", async () => {
    const { rag } = await loaded([doc("a"), doc("b")]);
    rag.selectDocument("b");
    await rag.removeDocument("b");
    expect(rag.activeDocumentId.value).toBe("a");
  });

  it("deleting the only document clears the selection", async () => {
    const { rag } = await loaded([doc("a")]);
    await rag.removeDocument("a");
    expect(rag.documents.value).toEqual([]);
    expect(rag.activeDocumentId.value).toBeNull();
    expect(rag.activeFileUrl.value).toBeNull();
  });

  it("deleting another document keeps the selection and page", async () => {
    const { rag } = await loaded([doc("a"), doc("b")]);
    rag.selectDocument("a", 2);
    await rag.removeDocument("b");
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.activePage.value).toBe(2);
  });

  it("delete failure shows the error", async () => {
    const { rag } = await loaded([doc("a")]);
    await rag.removeDocument("missing");
    expect(rag.error.value).toBe("Document not found");
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.loading.value).toBe(false);
  });

  it("ask sends the trimmed question and mode, and records the answer", async () => {
    const { rag, client } = await loaded([doc("a")]);
    rag.searchMode.value = "keyword";
    await rag.submitQuestion("  Why?  ");
    expect(client.ask).toHaveBeenCalledWith({ question: "Why?", mode: "keyword" });
    expect(rag.history.value).toEqual([
      { id: 1, question: "Why?", mode: "keyword", response: ANSWER, error: null },
    ]);
    expect(rag.asking.value).toBe(false);
  });

  it("ask is scoped to the active document only when the toggle is on", async () => {
    const { rag, client } = await loaded([doc("a"), doc("b")]);
    rag.selectDocument("b");
    rag.scopeToActiveDoc.value = true;
    await rag.submitQuestion("Scoped?");
    expect(client.ask).toHaveBeenLastCalledWith({
      question: "Scoped?",
      mode: "hybrid",
      document_ids: ["b"],
    });

    rag.selectDocument(null);
    await rag.submitQuestion("No document?");
    expect(client.ask).toHaveBeenLastCalledWith({ question: "No document?", mode: "hybrid" });
  });

  it("ignores blank questions", async () => {
    const { rag, client } = await loaded([doc("a")]);
    await rag.submitQuestion("   ");
    expect(client.ask).not.toHaveBeenCalled();
    expect(rag.history.value).toEqual([]);
  });

  it("shows the pending turn and ignores a second question while asking", async () => {
    const { rag, client } = await loaded([doc("a")]);
    let resolveAsk: (value: AskResponse) => void = () => {};
    client.ask.mockImplementationOnce(() => new Promise((resolve) => (resolveAsk = resolve)));

    const pending = rag.submitQuestion("First?");
    expect(rag.asking.value).toBe(true);
    expect(rag.history.value[0]).toMatchObject({ question: "First?", response: null, error: null });
    await rag.submitQuestion("Second?");
    expect(client.ask).toHaveBeenCalledOnce();

    resolveAsk(ANSWER);
    await pending;
    expect(rag.history.value.map((turn) => turn.response)).toEqual([ANSWER]);
  });

  it("ask failure is recorded in the turn and the banner", async () => {
    const { rag, client } = await loaded([doc("a")]);
    client.ask.mockRejectedValueOnce(new ApiError("Model provider error", 502));
    await rag.submitQuestion("Why?");
    expect(rag.history.value[0]).toMatchObject({ response: null, error: "Model provider error" });
    expect(rag.error.value).toBe("Model provider error");
    expect(rag.asking.value).toBe(false);
  });

  it("jumpToCitation switches document and page", async () => {
    const { rag } = await loaded([doc("a"), doc("b")]);
    rag.jumpToCitation(citation("b", 4));
    expect(rag.activeDocumentId.value).toBe("b");
    expect(rag.activePage.value).toBe(4);

    rag.jumpToCitation(citation("a", null));
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.activePage.value).toBe(1);
  });

  it("jumpToCitation ignores citations without a document", async () => {
    const { rag } = await loaded([doc("a")]);
    rag.selectDocument("a", 2);
    rag.jumpToCitation(citation(null, 3));
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.activePage.value).toBe(2);
    expect(rag.error.value).toBeNull();
  });

  it("jumpToCitation reports a cited document that is gone", async () => {
    const { rag } = await loaded([doc("a")]);
    rag.jumpToCitation(citation("deleted", 2));
    expect(rag.activeDocumentId.value).toBe("a");
    expect(rag.error.value).toBe("The cited document is no longer available");
  });
});
