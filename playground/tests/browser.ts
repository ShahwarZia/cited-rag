import { vi } from "vitest";

/**
 * Stubs the browser globals `useFloatingPanel` relies on: a 1280×800 window and a ResizeObserver.
 * Undo it with `vi.unstubAllGlobals()`.
 */
export function stubBrowser() {
  const stubWindow = {
    innerWidth: 1280,
    innerHeight: 800,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  };
  const sizeObserver = {
    observe: vi.fn(),
    disconnect: vi.fn(),
    /** Reports that the observed element changed size, as the browser does after layout. */
    notify: () => {},
  };
  vi.stubGlobal("window", stubWindow);
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe = sizeObserver.observe;
      disconnect = sizeObserver.disconnect;

      constructor(callback: () => void) {
        sizeObserver.notify = callback;
      }
    },
  );
  return { stubWindow, sizeObserver };
}
