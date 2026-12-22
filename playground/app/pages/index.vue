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
      <section class="min-h-0 min-w-0 flex-1">
        <ClientOnly>
          <PdfViewer v-model:page="activePage" :file-url="activeFileUrl" />
        </ClientOnly>
      </section>

      <!-- One element in both modes, so the chat keeps its state when it is docked or undocked.
           It owns the background, because one inside the chat would cover the inset unread ring. -->
      <div ref="chatPanel" class="bg-default" :class="chatPanelClass" :style="chatPanelStyle">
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
          :unread="unreadState"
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
import { type UnreadState, useUnreadNotice } from "../composables/useUnreadNotice";
import { createCitedRagClient } from "../utils/apiClient";

/** Lasting ring around the collapsed panel until its unread response is opened. */
const UNREAD_RING: Record<UnreadState, string> = {
  none: "",
  answer: "ring-2 ring-emerald-500/80",
  error: "ring-2 ring-rose-500/80",
};
/** Glow for the first seconds after a background response; it replaces the usual shadow. */
const UNREAD_GLOW: Record<UnreadState, string> = {
  none: "shadow-xl",
  answer: "shadow-[0_0_20px_rgba(16,185,129,0.55)]",
  error: "shadow-[0_0_20px_rgba(244,63,94,0.55)]",
};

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
const { unreadState, glowActive } = useUnreadNotice(asking, minimized, history);

/**
 * Docked: a right-hand pane on desktop, stacked under the viewer on narrow screens. Minimized,
 * it shrinks to a narrow rail or to the height of its input, and the viewer takes the space.
 */
const chatPanelClass = computed(() => {
  if (mode.value === "floating") {
    return [
      "fixed z-50 flex w-[380px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden",
      "rounded-lg border border-default transition-shadow duration-500",
      minimized.value ? "" : "h-[520px] max-h-[calc(100dvh-2rem)]",
      UNREAD_RING[unreadState.value],
      glowActive.value ? UNREAD_GLOW[unreadState.value] : "shadow-xl",
    ];
  }
  if (minimized.value) {
    return [
      "flex h-auto w-full shrink-0 flex-col border-t border-default",
      "lg:h-full lg:w-12 lg:border-s lg:border-t-0",
      // Raised, so the glow shows over the viewer. The ring is inset because this panel touches
      // the window edges, which would cut off an outer one.
      "relative z-10 ring-inset transition-shadow duration-500",
      UNREAD_RING[unreadState.value],
      glowActive.value ? UNREAD_GLOW[unreadState.value] : "",
    ];
  }
  return [
    "flex h-[45dvh] min-h-0 flex-col border-t border-default",
    "lg:h-auto lg:w-[420px] lg:border-s lg:border-t-0",
  ];
});
const chatPanelStyle = computed(() =>
  mode.value === "floating"
    ? { left: `${position.value.x}px`, top: `${position.value.y}px` }
    : undefined,
);

onMounted(refreshDocuments);
</script>
