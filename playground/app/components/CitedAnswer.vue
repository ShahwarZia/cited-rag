<template>
  <div class="space-y-2">
    <!-- Cited claims are spans, not buttons: a span wraps across lines with the text around it. -->
    <p class="whitespace-pre-wrap text-sm">
      <template v-for="(segment, index) in parsed.segments" :key="index">
        <template v-if="segment.type === 'text'">{{ segment.text }}</template>
        <template v-else>
          <span
            role="button"
            tabindex="0"
            :title="formatCitationTooltip(segment.citations)"
            class="cursor-pointer rounded-sm underline decoration-primary/50 decoration-dotted underline-offset-2 transition-colors hover:bg-primary/10 hover:decoration-primary focus-visible:outline-2 focus-visible:outline-primary"
            @click="jumpToClaim(segment.citations)"
            @keydown.enter.prevent="jumpToClaim(segment.citations)"
            @keydown.space.prevent="jumpToClaim(segment.citations)"
          >{{ segment.text }}</span>
          <template v-if="segment.citations.length > 1">
            <button
              v-for="citation in segment.citations"
              :key="citation.source_id"
              type="button"
              :title="formatCitationTooltip([citation])"
              :aria-label="`Open ${formatCitationLabel(citation)}`"
              class="ms-1 inline-flex rounded-full bg-primary/10 px-1.5 align-middle text-[10px] font-medium leading-4 text-primary transition-colors hover:bg-primary/20 focus-visible:outline-2 focus-visible:outline-primary"
              @click="emit('jump', citation)"
            >{{ formatPageLabel(citation) }}</button>
          </template>
        </template>
      </template>
    </p>

    <!-- Fallback for citations no marker refers to, e.g. when the model left the markers out. -->
    <div v-if="parsed.unreferenced.length > 0" class="flex flex-wrap gap-2">
      <UButton
        v-for="(citation, index) in parsed.unreferenced"
        :key="index"
        :label="`[${formatCitationLabel(citation)}]`"
        :title="formatCitationTooltip([citation])"
        :disabled="resolveCitationTarget(citation) === null"
        size="xs"
        variant="soft"
        @click="emit('jump', citation)"
      />
    </div>

    <details class="text-xs">
      <summary class="cursor-pointer select-none text-muted hover:text-default">
        Quotes &amp; verification ({{ response.citations.length }})
      </summary>
      <ul class="mt-2 space-y-2">
        <li v-for="(citation, index) in response.citations" :key="index" class="space-y-1">
          <div class="flex flex-wrap items-center gap-2">
            <UButton
              :label="formatCitationLabel(citation)"
              :disabled="resolveCitationTarget(citation) === null"
              size="xs"
              variant="link"
              class="p-0"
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
          <blockquote class="border-s-2 border-default ps-2 text-muted">
            “{{ citation.quote }}”
          </blockquote>
        </li>
      </ul>
    </details>
  </div>
</template>

<script setup lang="ts">
import { computed } from "vue";

import type { AskResponse, VerifiedCitation } from "../types/api";
import {
  formatCitationLabel,
  formatCitationTooltip,
  formatPageLabel,
  parseAnswerSegments,
  resolveCitationTarget,
} from "../utils/citations";

const props = defineProps<{
  /** A grounded answer; the chat panel shows refusals itself. */
  response: AskResponse;
}>();
const emit = defineEmits<{
  jump: [citation: VerifiedCitation];
}>();

/** Parsed once per answer instead of on every render of the chat. */
const parsed = computed(() =>
  parseAnswerSegments(props.response.answer, props.response.citations),
);

/** Opens a claim's first source; a claim with several sources also has a page pill for each. */
function jumpToClaim(citations: readonly VerifiedCitation[]): void {
  const [first] = citations;
  if (first !== undefined) {
    emit("jump", first);
  }
}
</script>
