<template>
  <template v-if="minimized">
    <!-- Quick-ask bar: sends questions without opening the history. While docked it is only for
         narrow screens; from lg up the rail below takes its place. -->
    <section class="flex items-end p-2" :class="floating ? 'gap-1' : 'gap-2 lg:hidden'">
      <!-- Only the handle starts a drag, so typing or clicking in the bar never moves it. -->
      <div
        v-if="floating"
        class="flex touch-none select-none items-center self-stretch px-0.5"
        :class="dragging ? 'cursor-grabbing' : 'cursor-grab'"
        aria-label="Drag to move the chat panel"
        @pointerdown="emit('handlePointerDown', $event)"
        @pointermove="emit('handlePointerMove', $event)"
        @pointerup="emit('handlePointerUp', $event)"
        @pointercancel="emit('handlePointerUp', $event)"
      >
        <UIcon name="i-lucide-grip-vertical" class="size-4 text-muted" />
      </div>
      <!-- Keyed by mode to remount it when undocking from the rail, which hides this bar: it only
           measures its rows on mount, so a long draft would otherwise show as a single line. -->
      <UTextarea
        :key="floating ? 'floating' : 'docked'"
        v-model="question"
        autoresize
        :rows="1"
        :maxrows="4"
        :placeholder="placeholder"
        :disabled="!hasDocuments"
        class="min-w-0 flex-1"
        aria-label="Question"
        @keydown="onQuestionKeydown"
      />
      <span
        v-if="asking"
        role="status"
        aria-label="Waiting for the answer"
        class="flex size-8 shrink-0 items-center justify-center"
      >
        <UIcon name="i-lucide-loader-circle" class="size-4 animate-spin text-muted" />
      </span>
      <UButton
        v-else-if="question.trim() !== ''"
        icon="i-lucide-send"
        size="sm"
        aria-label="Ask"
        :disabled="!canAsk"
        @click="submit"
      />
      <UButton
        :icon="floating ? 'i-lucide-panel-right' : 'i-lucide-picture-in-picture-2'"
        size="sm"
        color="neutral"
        variant="ghost"
        :aria-label="floating ? 'Dock chat panel' : 'Undock chat panel'"
        :title="floating ? 'Dock' : 'Undock'"
        @click="emit('toggleMode')"
      />
      <div class="relative shrink-0">
        <UButton
          icon="i-lucide-chevron-up"
          size="sm"
          color="neutral"
          variant="ghost"
          :aria-label="EXPAND_LABELS[unread]"
          title="Expand"
          @click="emit('toggleMinimized')"
        />
        <span
          class="pointer-events-none absolute end-1 top-1 size-2 rounded-full"
          :class="UNREAD_DOT[unread]"
        />
      </div>
    </section>

    <!-- Rail: the docked panel on desktop, too narrow for the question box. -->
    <section v-if="!floating" class="hidden flex-1 flex-col items-center gap-2 py-3 lg:flex">
      <div class="relative">
        <UButton
          icon="i-lucide-panel-right-open"
          size="sm"
          color="neutral"
          variant="ghost"
          :aria-label="EXPAND_LABELS[unread]"
          title="Expand"
          @click="emit('toggleMinimized')"
        />
        <!-- A badge, not the button's loading state, which would block expanding. -->
        <span
          v-if="asking"
          role="status"
          aria-label="Waiting for the answer"
          class="pointer-events-none absolute -end-1 -top-1 flex rounded-full bg-default p-0.5"
        >
          <UIcon name="i-lucide-loader-circle" class="size-3 animate-spin text-muted" />
        </span>
        <span
          v-else
          class="pointer-events-none absolute end-1 top-1 size-2 rounded-full"
          :class="UNREAD_DOT[unread]"
        />
      </div>
      <UButton
        icon="i-lucide-picture-in-picture-2"
        size="sm"
        color="neutral"
        variant="ghost"
        aria-label="Undock chat panel"
        title="Undock"
        @click="emit('toggleMode')"
      />
      <h2 class="text-xs font-semibold text-muted [writing-mode:vertical-rl]">Ask</h2>
    </section>
  </template>

  <section v-else class="flex h-full min-h-0 flex-col">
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
          v-if="floating"
          icon="i-lucide-chevron-down"
          aria-label="Minimize chat"
          title="Minimize"
          size="xs"
          color="neutral"
          variant="ghost"
          @click="emit('toggleMinimized')"
        />
        <!-- Its icon points where the docked panel goes: down, or to the right edge on desktop. -->
        <UButton
          v-else
          aria-label="Collapse chat"
          title="Collapse"
          size="xs"
          color="neutral"
          variant="ghost"
          @click="emit('toggleMinimized')"
        >
          <template #leading>
            <UIcon name="i-lucide-chevron-down" class="size-4 lg:hidden" />
            <UIcon name="i-lucide-panel-right-close" class="hidden size-4 lg:block" />
          </template>
        </UButton>
      </div>

      <div class="flex w-full flex-wrap items-center gap-3">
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

    <div ref="scroller" class="min-h-0 flex-1 space-y-5 overflow-y-auto p-3">
      <p v-if="history.length === 0" class="text-sm text-muted">
        Ask a question about your documents. Answers cite the pages they come from; click a
        cited sentence to open its page.
      </p>

      <article v-for="turn in history" :key="turn.id" class="space-y-2">
        <!-- pre-wrap keeps the line breaks typed with Shift+Enter. -->
        <p
          class="ms-auto w-fit max-w-[90%] whitespace-pre-wrap rounded-lg bg-primary/10 px-3 py-2 text-sm"
        >{{ turn.question }}</p>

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
          <CitedAnswer v-else :response="turn.response" @jump="emit('jump', $event)" />

          <p v-if="turn.response.dropped_citations > 0" class="text-xs text-muted">
            {{ turn.response.dropped_citations }}
            {{ turn.response.dropped_citations === 1 ? "citation was" : "citations were" }}
            dropped because they could not be matched to a retrieved source.
          </p>

          <p class="text-xs text-dimmed">
            {{ turn.response.mode }} · {{ turn.response.retrieved_count }} retrieved
            <template v-if="turn.response.model"> · {{ turn.response.model }}</template>
          </p>
        </template>
      </article>
    </div>

    <form class="flex items-end gap-2 border-t border-default p-3" @submit.prevent="submit">
      <UTextarea
        v-model="question"
        autoresize
        :rows="1"
        :maxrows="4"
        :placeholder="placeholder"
        :disabled="!hasDocuments"
        class="min-w-0 flex-1"
        aria-label="Question"
        @keydown="onQuestionKeydown"
      />
      <UButton type="submit" label="Ask" icon="i-lucide-send" :loading="asking" :disabled="!canAsk" />
    </form>
  </section>
</template>

<script setup lang="ts">
import { computed, nextTick, ref, useTemplateRef, watch } from "vue";

import type { QaTurn } from "../composables/useCitedRag";
import type { UnreadState } from "../composables/useUnreadNotice";
import type { SearchMode, VerifiedCitation } from "../types/api";

const SEARCH_MODE_ITEMS: { label: string; value: SearchMode }[] = [
  { label: "Hybrid", value: "hybrid" },
  { label: "Vector", value: "vector" },
  { label: "Keyword", value: "keyword" },
];
/** Spoken label of the expand button, so screen readers also learn what its dot shows. */
const EXPAND_LABELS: Record<UnreadState, string> = {
  none: "Expand chat",
  answer: "Expand chat, new answer",
  error: "Expand chat, the question failed",
};
/** Status dot on the expand button: whether an unseen answer or a failure is waiting. */
const UNREAD_DOT: Record<UnreadState, string> = {
  none: "hidden",
  answer: "bg-emerald-500",
  error: "bg-rose-500",
};

const props = defineProps<{
  history: QaTurn[];
  asking: boolean;
  hasDocuments: boolean;
  hasActiveDocument: boolean;
  floating: boolean;
  minimized: boolean;
  dragging: boolean;
  /** A response that arrived while minimized and has not been seen yet. */
  unread: UnreadState;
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
const placeholder = computed(() =>
  props.hasDocuments ? "Ask about your documents…" : "Upload a PDF first",
);

// Follow the conversation: new turns, their answers, and the history when it is reopened.
watch([() => props.history, () => props.minimized], scrollToLatest, { deep: true, flush: "post" });

/** Enter sends; Shift+Enter adds a line, and Enter that confirms an IME candidate is left alone. */
function onQuestionKeydown(event: KeyboardEvent): void {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) {
    return;
  }
  event.preventDefault();
  submit();
}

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
