<template>
  <div class="flex h-dvh flex-col">
    <DocumentBar
      :api-base="apiBase"
      :documents="documents"
      :active-document-id="activeDocumentId"
      :loading="loading"
      :uploading="uploading"
      :error="error"
      @select="selectDocument"
      @upload="uploadPdf"
      @delete="removeDocument"
      @dismiss-error="clearError"
    />

    <main class="flex min-h-0 flex-1 flex-col lg:flex-row">
      <section class="min-h-0 flex-1">
        <ClientOnly>
          <PdfViewer v-model:page="activePage" :file-url="activeFileUrl" />
        </ClientOnly>
      </section>

      <!-- One element in both modes, so the chat keeps its state when it is docked or undocked. -->
      <div ref="chatPanel" :class="chatPanelClass" :style="chatPanelStyle">
        <ChatPanel
          v-model:search-mode="searchMode"
          v-model:scope-to-active-doc="scopeToActiveDoc"
          :history="history"
          :asking="asking"
          :has-documents="documents.length > 0"
          :has-active-document="activeDocument !== null"
          :floating="mode === 'floating'"
          :minimized="minimized"
          :dragging="dragging"
          @ask="submitQuestion"
          @jump="jumpToCitation"
          @toggle-mode="toggleMode"
          @toggle-minimized="toggleMinimized"
          @handle-pointer-down="onPointerDown"
          @handle-pointer-move="onPointerMove"
          @handle-pointer-up="onPointerUp"
        />
      </div>
    </main>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, useTemplateRef } from "vue";

import { useCitedRag } from "../composables/useCitedRag";
import { useFloatingPanel } from "../composables/useFloatingPanel";
import { createCitedRagClient } from "../utils/apiClient";

const apiBase = useRuntimeConfig().public.apiBase;
const client = createCitedRagClient(apiBase);

const chatPanel = useTemplateRef<HTMLElement>("chatPanel");
const {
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
} = useCitedRag(client);
const {
  mode,
  minimized,
  position,
  dragging,
  toggleMode,
  toggleMinimized,
  onPointerDown,
  onPointerMove,
  onPointerUp,
} = useFloatingPanel(chatPanel);

/** Docked: a right-hand pane on desktop, stacked under the viewer on narrow screens. */
const chatPanelClass = computed(() => {
  if (mode.value === "floating") {
    return [
      "fixed z-50 flex w-[380px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden",
      "rounded-lg border border-default shadow-xl",
      minimized.value ? "" : "h-[520px] max-h-[calc(100dvh-2rem)]",
    ];
  }
  return [
    "flex min-h-0 flex-col border-t border-default lg:w-[420px] lg:border-s lg:border-t-0",
    minimized.value ? "" : "h-[45dvh] lg:h-auto",
  ];
});
const chatPanelStyle = computed(() =>
  mode.value === "floating"
    ? { left: `${position.value.x}px`, top: `${position.value.y}px` }
    : undefined,
);

onMounted(refreshDocuments);
</script>
