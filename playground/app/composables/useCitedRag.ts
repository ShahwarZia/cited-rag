import { computed, ref } from "vue";

import type {
  AskRequest,
  AskResponse,
  SearchMode,
  StoredDocument,
  VerifiedCitation,
} from "../types/api";
import { ApiError, type CitedRagClient } from "../utils/apiClient";
import { resolveCitationTarget } from "../utils/citations";

/** One question and its outcome, kept in memory for this browser session only. */
export interface QaTurn {
  id: number;
  question: string;
  mode: SearchMode;
  /** Null while the answer is pending or when the request failed. */
  response: AskResponse | null;
  /** Error message when the request failed. */
  error: string | null;
}

/**
 * Playground state and actions on top of a cited-rag client.
 * The client is injected so tests can pass a fake and the page can pass one built from runtime config.
 */
export function useCitedRag(client: CitedRagClient) {
  const documents = ref<StoredDocument[]>([]);
  const activeDocumentId = ref<string | null>(null);
  const activePage = ref(1);
  const loading = ref(false);
  const uploading = ref(false);
  const asking = ref(false);
  /** Message for the error banner; null hides it. */
  const error = ref<string | null>(null);
  const searchMode = ref<SearchMode>("hybrid");
  /** Restrict questions to the document shown in the viewer. */
  const scopeToActiveDoc = ref(false);
  const history = ref<QaTurn[]>([]);
  /** Source of unique turn ids, used as list keys. */
  let nextTurnId = 1;

  const activeDocument = computed(
    () => documents.value.find((doc) => doc.id === activeDocumentId.value) ?? null,
  );
  /** URL of the active document's PDF, for the viewer. */
  const activeFileUrl = computed(() =>
    activeDocumentId.value === null ? null : client.documentFileUrl(activeDocumentId.value),
  );

  async function refreshDocuments(): Promise<void> {
    loading.value = true;
    error.value = null;
    try {
      documents.value = await client.listDocuments();
      if (activeDocument.value === null) {
        selectDocument(documents.value[0]?.id ?? null);
      }
    } catch (caught) {
      error.value = errorMessage(caught);
    } finally {
      loading.value = false;
    }
  }

  async function uploadPdf(file: File): Promise<void> {
    uploading.value = true;
    error.value = null;
    try {
      const result = await client.uploadDocument(file);
      documents.value = await client.listDocuments();
      selectDocument(result.document.id);
    } catch (caught) {
      error.value = errorMessage(caught);
    } finally {
      uploading.value = false;
    }
  }

  async function removeDocument(documentId: string): Promise<void> {
    loading.value = true;
    error.value = null;
    try {
      const removedIndex = documents.value.findIndex((doc) => doc.id === documentId);
      await client.deleteDocument(documentId);
      documents.value = await client.listDocuments();
      if (activeDocumentId.value === documentId) {
        // Select the document that took the removed one's place, or the new last one.
        const next = documents.value[Math.min(removedIndex, documents.value.length - 1)];
        selectDocument(next?.id ?? null);
      }
    } catch (caught) {
      error.value = errorMessage(caught);
    } finally {
      loading.value = false;
    }
  }

  function selectDocument(documentId: string | null, page = 1): void {
    activeDocumentId.value = documentId;
    activePage.value = page;
  }

  async function submitQuestion(question: string): Promise<void> {
    const trimmed = question.trim();
    if (!trimmed || asking.value) {
      return;
    }
    const request: AskRequest = { question: trimmed, mode: searchMode.value };
    if (scopeToActiveDoc.value && activeDocumentId.value !== null) {
      request.document_ids = [activeDocumentId.value];
    }
    history.value.push({
      id: nextTurnId++,
      question: trimmed,
      mode: searchMode.value,
      response: null,
      error: null,
    });
    // Mutate the reactive copy the array now holds, so the pending turn updates in place.
    const turn = history.value[history.value.length - 1]!;
    asking.value = true;
    error.value = null;
    try {
      turn.response = await client.ask(request);
    } catch (caught) {
      turn.error = errorMessage(caught);
      error.value = turn.error;
    } finally {
      asking.value = false;
    }
  }

  function jumpToCitation(citation: VerifiedCitation): void {
    const target = resolveCitationTarget(citation);
    if (target === null) {
      return;
    }
    if (!documents.value.some((doc) => doc.id === target.documentId)) {
      error.value = "The cited document is no longer available";
      return;
    }
    selectDocument(target.documentId, target.pageNumber);
  }

  function clearError(): void {
    error.value = null;
  }

  return {
    documents,
    activeDocumentId,
    activePage,
    loading,
    uploading,
    asking,
    error,
    searchMode,
    scopeToActiveDoc,
    history,
    activeDocument,
    activeFileUrl,
    refreshDocuments,
    uploadPdf,
    removeDocument,
    selectDocument,
    submitQuestion,
    jumpToCitation,
    clearError,
  };
}

/** Show API messages as-is; never surface internals of unexpected errors. */
function errorMessage(caught: unknown): string {
  return caught instanceof ApiError ? caught.message : "Something went wrong";
}
