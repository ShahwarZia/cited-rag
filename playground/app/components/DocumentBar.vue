<template>
  <header class="flex flex-col gap-2 border-b border-default px-4 py-3">
    <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
      <div class="flex items-center gap-2">
        <h1 class="text-lg font-semibold">cited-rag Playground</h1>
        <UBadge label="API Reference Client" variant="subtle" />
      </div>
      <UButton
        :to="`${apiBase}/docs`"
        target="_blank"
        label="API Docs"
        icon="i-lucide-book-open"
        trailing-icon="i-lucide-external-link"
        color="neutral"
        variant="link"
      />

      <div class="ms-auto flex flex-wrap items-center gap-2">
        <UIcon
          v-if="loading"
          name="i-lucide-loader-circle"
          class="size-5 animate-spin text-muted"
          aria-label="Loading"
        />
        <USelect
          :model-value="activeDocumentId ?? undefined"
          :items="documentItems"
          :disabled="documents.length === 0"
          placeholder="No documents yet"
          class="w-72 max-w-full"
          aria-label="Document"
          @update:model-value="onSelect"
        />
        <!-- Hidden native picker, opened by the Upload PDF button. -->
        <input
          ref="fileInput"
          type="file"
          accept="application/pdf"
          class="hidden"
          @change="onFileChosen"
        >
        <UButton
          label="Upload PDF"
          icon="i-lucide-upload"
          :loading="uploading"
          @click="fileInput?.click()"
        />
        <UButton
          label="Delete"
          icon="i-lucide-trash-2"
          color="error"
          variant="soft"
          :disabled="activeDocument === null || loading"
          @click="onDelete"
        />
      </div>
    </div>

    <UAlert
      v-if="error"
      :title="error"
      icon="i-lucide-circle-alert"
      color="error"
      variant="subtle"
      close
      @update:open="emit('dismissError')"
    />
  </header>
</template>

<script setup lang="ts">
import { computed, useTemplateRef } from "vue";

import type { StoredDocument } from "../types/api";

const props = defineProps<{
  /** Backend base URL, used for the API Docs link. */
  apiBase: string;
  documents: StoredDocument[];
  activeDocumentId: string | null;
  loading: boolean;
  uploading: boolean;
  error: string | null;
}>();
const emit = defineEmits<{
  select: [documentId: string];
  upload: [file: File];
  delete: [documentId: string];
  dismissError: [];
}>();

const fileInput = useTemplateRef<HTMLInputElement>("fileInput");

const documentItems = computed(() =>
  props.documents.map((doc) => ({
    label: `${doc.filename} (${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"})`,
    value: doc.id,
  })),
);
const activeDocument = computed(
  () => props.documents.find((doc) => doc.id === props.activeDocumentId) ?? null,
);

function onSelect(documentId: string): void {
  emit("select", documentId);
}

function onFileChosen(event: Event): void {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  // Clear the input so choosing the same file again still fires `change`.
  input.value = "";
  if (file) {
    emit("upload", file);
  }
}

function onDelete(): void {
  const doc = activeDocument.value;
  if (doc && window.confirm(`Delete "${doc.filename}" and its stored PDF?`)) {
    emit("delete", doc.id);
  }
}
</script>
