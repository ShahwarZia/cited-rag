import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { nextTick, ref } from "vue";

import type { QaTurn } from "../app/composables/useCitedRag";
import { GLOW_DURATION_MS, useUnreadNotice } from "../app/composables/useUnreadNotice";
import type { AskResponse } from "../app/types/api";
import { runInScope } from "./scope";

const ANSWER: AskResponse = {
  grounded: true,
  answer: "Because [S1].",
  citations: [],
  dropped_citations: 0,
  mode: "hybrid",
  retrieved_count: 1,
  model: "fake-model",
};

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

/** The notice with the page's inputs as plain refs, collapsed unless told otherwise. */
function notice(collapsedAtStart = true) {
  const asking = ref(false);
  const collapsed = ref(collapsedAtStart);
  const history = ref<QaTurn[]>([]);
  const { scope, result } = runInScope(() => useUnreadNotice(asking, collapsed, history));

  /** Plays one question from start to finish, as `useCitedRag.submitQuestion` does. */
  async function answerQuestion(error: string | null = null): Promise<void> {
    asking.value = true;
    await nextTick();
    history.value.push({
      id: history.value.length + 1,
      question: "Why?",
      mode: "hybrid",
      response: error === null ? ANSWER : null,
      error,
    });
    asking.value = false;
    await nextTick();
  }

  return { collapsed, scope, answerQuestion, ...result };
}

describe("useUnreadNotice", () => {
  it("flags an answer that arrives while collapsed and glows for six seconds", async () => {
    const { unreadState, glowActive, answerQuestion } = notice();
    await answerQuestion();
    expect(unreadState.value).toBe("answer");
    expect(glowActive.value).toBe(true);

    vi.advanceTimersByTime(GLOW_DURATION_MS - 1);
    expect(glowActive.value).toBe(true);
    vi.advanceTimersByTime(1);
    expect(glowActive.value).toBe(false);
    expect(unreadState.value).toBe("answer");
  });

  it("flags a failed question as an error", async () => {
    const { unreadState, glowActive, answerQuestion } = notice();
    await answerQuestion("Model provider error");
    expect(unreadState.value).toBe("error");
    expect(glowActive.value).toBe(true);
  });

  it("stays quiet when the answer arrives while the chat is open", async () => {
    const { unreadState, glowActive, answerQuestion } = notice(false);
    await answerQuestion();
    expect(unreadState.value).toBe("none");
    expect(glowActive.value).toBe(false);
  });

  it("clears the notice and the glow when the chat is expanded or docked", async () => {
    const { unreadState, glowActive, collapsed, answerQuestion } = notice();
    await answerQuestion();
    collapsed.value = false;
    await nextTick();
    expect(unreadState.value).toBe("none");
    expect(glowActive.value).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("restarts the glow when another response arrives", async () => {
    const { glowActive, answerQuestion } = notice();
    await answerQuestion();
    vi.advanceTimersByTime(GLOW_DURATION_MS - 1_000);
    await answerQuestion();

    vi.advanceTimersByTime(GLOW_DURATION_MS - 1);
    expect(glowActive.value).toBe(true);
    expect(vi.getTimerCount()).toBe(1);
    vi.advanceTimersByTime(1);
    expect(glowActive.value).toBe(false);
  });

  it("cancels a pending glow when its scope ends", async () => {
    const { glowActive, scope, answerQuestion } = notice();
    await answerQuestion();
    scope.stop();
    expect(glowActive.value).toBe(false);
    expect(vi.getTimerCount()).toBe(0);
  });
});
