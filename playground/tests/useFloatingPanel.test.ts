import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ref } from "vue";

import { useFloatingPanel } from "../app/composables/useFloatingPanel";
import { runInScope } from "./scope";

/** Stand-in for the browser window: a viewport size and spies for the resize listener. */
function fakeWindow() {
  return {
    innerWidth: 1280,
    innerHeight: 800,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  };
}

let stubWindow: ReturnType<typeof fakeWindow>;

beforeEach(() => {
  stubWindow = fakeWindow();
  vi.stubGlobal("window", stubWindow);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function floatingPanel() {
  return runInScope(() => useFloatingPanel(ref<HTMLElement | null>(null)));
}

describe("useFloatingPanel", () => {
  it("docking a collapsed panel opens it expanded", async () => {
    const { result: panel } = floatingPanel();
    await panel.toggleMode();
    await panel.toggleMinimized();
    expect(panel.mode.value).toBe("floating");
    expect(panel.minimized.value).toBe(true);

    await panel.toggleMode();
    expect(panel.mode.value).toBe("docked");
    expect(panel.minimized.value).toBe(false);
  });

  it("ignores minimizing while docked", async () => {
    const { result: panel } = floatingPanel();
    await panel.toggleMinimized();
    expect(panel.mode.value).toBe("docked");
    expect(panel.minimized.value).toBe(false);
  });

  it("stops listening for resizes when its scope ends", () => {
    const { scope } = floatingPanel();
    expect(stubWindow.addEventListener).toHaveBeenCalledWith("resize", expect.any(Function));
    const listener = stubWindow.addEventListener.mock.calls[0]?.[1];

    scope.stop();
    expect(stubWindow.removeEventListener).toHaveBeenCalledWith("resize", listener);
  });
});
