import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { shallowRef } from "vue";

import { useFloatingPanel } from "../app/composables/useFloatingPanel";
import { DEFAULT_PANEL_MARGIN } from "../app/utils/floatingPanel";
import { stubBrowser } from "./browser";
import { runInScope } from "./scope";

let browser: ReturnType<typeof stubBrowser>;

beforeEach(() => {
  browser = stubBrowser();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/** The composable on a fake element; a test can change `size`, which is all it measures. */
function floatingPanel(size = { offsetWidth: 380, offsetHeight: 520 }) {
  return runInScope(() => useFloatingPanel(shallowRef(size as HTMLElement)));
}

/** A pointer event on the drag handle, with only the parts the composable reads. */
function pointer(clientX: number, clientY: number): PointerEvent {
  const handle = {
    setPointerCapture: vi.fn(),
    hasPointerCapture: () => true,
    releasePointerCapture: vi.fn(),
  };
  return {
    button: 0,
    pointerId: 1,
    clientX,
    clientY,
    currentTarget: handle,
    preventDefault: vi.fn(),
  } as unknown as PointerEvent;
}

describe("useFloatingPanel", () => {
  it.each(["docked", "floating"] as const)("collapses and expands while %s", (mode) => {
    const { result: panel } = floatingPanel();
    if (mode === "floating") {
      panel.toggleMode();
    }
    panel.toggleMinimized();
    expect(panel.minimized.value).toBe(true);
    panel.toggleMinimized();
    expect(panel.minimized.value).toBe(false);
    expect(panel.mode.value).toBe(mode);
  });

  it("docking a collapsed panel opens it expanded", () => {
    const { result: panel } = floatingPanel();
    panel.toggleMode();
    panel.toggleMinimized();
    expect(panel.mode.value).toBe("floating");
    expect(panel.minimized.value).toBe(true);

    panel.toggleMode();
    expect(panel.mode.value).toBe("docked");
    expect(panel.minimized.value).toBe(false);
  });

  it("undocking a collapsed panel keeps it collapsed, in the bottom-right corner", () => {
    const { result: panel } = floatingPanel({ offsetWidth: 380, offsetHeight: 50 });
    panel.toggleMinimized();
    panel.toggleMode();
    expect(panel.mode.value).toBe("floating");
    expect(panel.minimized.value).toBe(true);
    expect(panel.position.value).toEqual({
      x: 1280 - 380 - DEFAULT_PANEL_MARGIN,
      y: 800 - 50 - DEFAULT_PANEL_MARGIN,
    });
  });

  it("moves up from the bottom edge while it grows, then returns", () => {
    const bar = { offsetWidth: 380, offsetHeight: 50 };
    const { result: panel } = floatingPanel(bar);
    panel.toggleMode();
    panel.toggleMinimized();
    const { x, y } = panel.position.value;
    panel.onPointerDown(pointer(x, y));
    panel.onPointerMove(pointer(x, 5_000));
    panel.onPointerUp(pointer(x, 5_000));
    const dropped = { x, y: 800 - 50 - DEFAULT_PANEL_MARGIN };
    expect(panel.position.value).toEqual(dropped);

    bar.offsetHeight = 110;
    browser.sizeObserver.notify();
    expect(panel.position.value).toEqual({ x, y: 800 - 110 - DEFAULT_PANEL_MARGIN });

    bar.offsetHeight = 50;
    browser.sizeObserver.notify();
    expect(panel.position.value).toEqual(dropped);
  });

  it("stops watching the window and the panel when its scope ends", () => {
    const { stubWindow, sizeObserver } = browser;
    const { scope } = floatingPanel();
    expect(sizeObserver.observe).toHaveBeenCalledOnce();
    expect(stubWindow.addEventListener).toHaveBeenCalledWith("resize", expect.any(Function));
    const listener = stubWindow.addEventListener.mock.calls[0]?.[1];
    sizeObserver.disconnect.mockClear();

    scope.stop();
    expect(stubWindow.removeEventListener).toHaveBeenCalledWith("resize", listener);
    expect(sizeObserver.disconnect).toHaveBeenCalledOnce();
  });
});
