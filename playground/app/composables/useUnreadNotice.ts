import { onScopeDispose, ref, watch, type Ref } from "vue";

import type { QaTurn } from "./useCitedRag";

/** What the collapsed panel signals: nothing, a new answer, or a failed question. */
export type UnreadState = "none" | "answer" | "error";

/** How long the collapsed panel glows after a background response arrives. */
export const GLOW_DURATION_MS = 6_000;

/**
 * Flags a response that arrives while the chat is minimized, docked or floating, until it is
 * expanded. The newest turn in `history` tells an answer from a failure.
 */
export function useUnreadNotice(
  asking: Readonly<Ref<boolean>>,
  minimized: Readonly<Ref<boolean>>,
  history: Readonly<Ref<readonly QaTurn[]>>,
) {
  const unreadState = ref<UnreadState>("none");
  /** True for the first seconds after a response, on top of the lasting unread ring. */
  const glowActive = ref(false);
  /** Pending timeout that turns the glow off. */
  let glowTimer: ReturnType<typeof setTimeout> | undefined;

  watch(asking, (isAsking, wasAsking) => {
    if (wasAsking && !isAsking && minimized.value) {
      const latest = history.value.at(-1);
      notify(latest !== undefined && latest.error !== null ? "error" : "answer");
    }
  });
  watch(minimized, (isMinimized) => {
    if (!isMinimized) {
      clear();
    }
  });
  onScopeDispose(stopGlow);

  function notify(state: Exclude<UnreadState, "none">): void {
    unreadState.value = state;
    stopGlow();
    glowActive.value = true;
    glowTimer = setTimeout(stopGlow, GLOW_DURATION_MS);
  }

  function clear(): void {
    unreadState.value = "none";
    stopGlow();
  }

  function stopGlow(): void {
    clearTimeout(glowTimer);
    glowTimer = undefined;
    glowActive.value = false;
  }

  return { unreadState, glowActive };
}
