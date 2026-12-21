<template>
  <section class="flex h-full min-h-0 flex-col bg-default">
    <header class="flex flex-wrap items-center gap-2 border-b border-default px-3 py-2">
      <!-- Drag handle; pointer capture keeps the drag going outside it. -->
      <div
        v-if="floating"
        class="flex touch-none select-none items-center gap-1"
        :class="dragging ? 'cursor-grabbing' : 'cursor-grab'"
        aria-label="Drag to move the chat panel"
        @pointerdown="emit('handlePointerDown', $event)"
        @pointermove="emit('handlePointerMove', $event)"
        @pointerup="emit('handlePointerUp', $event)"
        @pointercancel="emit('handlePointerUp', $event)"
      >
        <UIcon name="i-lucide-grip-vertical" class="size-4 text-muted" />
        <h2 class="text-sm font-semibold">Ask</h2>
      </div>
      <h2 v-else class="text-sm font-semibold">Ask</h2>

      <div class="ms-auto flex items-center gap-1">
        <UButton
          :icon="floating ? 'i-lucide-panel-right' : 'i-lucide-picture-in-picture-2'"
          :label="floating ? 'Dock' : 'Undock'"
          size="xs"
          color="neutral"
          variant="ghost"
          @click="emit('toggleMode')"
        />
        <UButton
          :icon="minimized ? 'i-lucide-chevron-up' : 'i-lucide-chevron-down'"
          :aria-label="minimized ? 'Expand' : 'Minimize'"
          :title="minimized ? 'Expand' : 'Minimize'"
          size="xs"
          color="neutral"
          variant="ghost"
          @click="emit('toggleMinimized')"
        />
      </div>

      <div v-show="!minimized" class="flex w-full flex-wrap items-center gap-3">
        <USelect
          v-model="searchMode"
          :items="SEARCH_MODE_ITEMS"
          size="xs"
          class="w-28"
          aria-label="Search mode"
        />
        <USwitch
          v-model="scopeToActiveDoc"
          label="Current doc only"
          size="xs"
          :disabled="!hasActiveDocument"
        />
      </div>
    </header>

    <div v-show="!minimized" ref="scroller" class="min-h-0 flex-1 space-y-5 overflow-y-auto p-3">
      <p v-if="history.length === 0" class="text-sm text-muted">
        Ask a question about your documents. Answers cite the pages they come from; click a
        citation to open that page.
      </p>

      <article v-for="turn in history" :key="turn.id" class="space-y-2">
        <p class="ms-auto w-fit max-w-[90%] rounded-lg bg-primary/10 px-3 py-2 text-sm">
          {{ turn.question }}
        </p>

        <p v-if="turn.response === null && turn.error === null" class="flex items-center gap-2 text-sm text-muted">
          <UIcon name="i-lucide-loader-circle" class="size-4 animate-spin" />
          Searching ({{ turn.mode }})…
        </p>
        <UAlert v-else-if="turn.error !== null" :title="turn.error" color="error" variant="subtle" />
        <template v-else-if="turn.response !== null">
          <UAlert
            v-if="!turn.response.grounded"
            title="Not answered: the sources lack evidence"
            :description="turn.response.answer"
            icon="i-lucide-shield-alert"
            color="warning"
            variant="subtle"
          />
          <p v-else class="whitespace-pre-wrap text-sm">{{ turn.response.answer }}</p>

          <p v-if="turn.response.dropped_citations > 0" class="text-xs text-muted">
            {{ turn.response.dropped_citations }}
            {{ turn.response.dropped_citations === 1 ? "citation was" : "citations were" }}
            dropped because they could not be matched to a retrieved source.
          </p>

          <ul v-if="turn.response.citations.length > 0" class="space-y-2">
            <li v-for="(citation, index) in turn.response.citations" :key="index" class="space-y-1">
              <div class="flex flex-wrap items-center gap-2">
                <UButton
                  :label="`[${formatCitationLabel(citation)}]`"
                  :disabled="resolveCitationTarget(citation) === null"
                  size="xs"
                  variant="soft"
                  @click="emit('jump', citation)"
                />
                <UBadge
                  v-if="!citation.quote_verified"
                  label="quote unverified"
                  size="sm"
                  color="neutral"
                  variant="outline"
                />
              </div>
              <blockquote class="line-clamp-3 border-s-2 border-default ps-2 text-xs text-muted">
                “{{ citation.quote }}”
              </blockquote>
            </li>
          </ul>

          <p class="text-xs text-dimmed">
            {{ turn.response.mode }} · {{ turn.response.retrieved_count }} retrieved
            <template v-if="turn.response.model"> · {{ turn.response.model }}</template>
          </p>
        </template>
      </article>
    </div>

    <form v-show="!minimized" class="flex gap-2 border-t border-default p-3" @submit.prevent="submit">
      <UInput
        v-model="question"
        :placeholder="hasDocuments ? 'Ask about your documents…' : 'Upload a PDF first'"
        :disabled="asking || !hasDocuments"
        class="flex-1"
        aria-label="Question"
      />
      <UButton type="submit" label="Ask" icon="i-lucide-send" :loading="asking" :disabled="!canAsk" />
    </form>
  </section>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from "vue";

import type { QaTurn } from "../composables/useCitedRag";
import type { SearchMode, VerifiedCitation } from "../types/api";
import { formatCitationLabel, resolveCitationTarget } from "../utils/citations";

const SEARCH_MODE_ITEMS: { label: string; value: SearchMode }[] = [
  { label: "Hybrid", value: "hybrid" },
  { label: "Vector", value: "vector" },
  { label: "Keyword", value: "keyword" },
];

const props = defineProps<{
  history: QaTurn[];
  asking: boolean;
  hasDocuments: boolean;
  hasActiveDocument: boolean;
  floating: boolean;
  minimized: boolean;
  dragging: boolean;
}>();
const searchMode = defineModel<SearchMode>("searchMode", { required: true });
const scopeToActiveDoc = defineModel<boolean>("scopeToActiveDoc", { required: true });
const emit = defineEmits<{
  ask: [question: string];
  jump: [citation: VerifiedCitation];
  toggleMode: [];
  toggleMinimized: [];
  handlePointerDown: [event: PointerEvent];
  handlePointerMove: [event: PointerEvent];
  handlePointerUp: [event: PointerEvent];
}>();

const scroller = useTemplateRef<HTMLElement>("scroller");
const question = ref("");

const canAsk = computed(() => props.hasDocuments && !props.asking && question.value.trim() !== "");

// Follow the conversation: new turns and their answers scroll into view.
watch(() => props.history, scrollToLatest, { deep: true, flush: "post" });

function submit(): void {
  if (!canAsk.value) {
    return;
  }
  emit("ask", question.value);
  question.value = "";
}

async function scrollToLatest(): Promise<void> {
  await nextTick();
  const element = scroller.value;
  if (element) {
    element.scrollTop = element.scrollHeight;
  }
}
</script>
