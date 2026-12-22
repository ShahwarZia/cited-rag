import { onScopeDispose, ref, watch, type Ref } from "vue";

import {
  type Point,
  type Size,
  clampPanelPosition,
  defaultFloatingPosition,
} from "../utils/floatingPanel";

export type PanelMode = "docked" | "floating";

/** Sizes used to place the panel when undocking, before its floating size can be measured. */
const FLOATING_SIZE_ESTIMATE: Size = { width: 380, height: 520 };
const MINIMIZED_SIZE_ESTIMATE: Size = { width: 380, height: 50 };

/**
 * Dock/undock, minimize and drag state for a panel that floats in fixed position.
 * `panel` is the floating element, measured to keep it inside the viewport.
 */
export function useFloatingPanel(panel: Readonly<Ref<HTMLElement | null>>) {
  const mode = ref<PanelMode>("docked");
  const minimized = ref(false);
  /** Top-left corner while floating, in viewport pixels. */
  const position = ref<Point>({ x: 0, y: 0 });
  const dragging = ref(false);
  /** Where the panel was last placed; `position` leaves this point only to stay on screen. */
  let anchor: Point = { x: 0, y: 0 };
  /** Pointer position relative to the panel's corner, fixed when a drag starts. */
  let dragOffset: Point | null = null;

  // A floating panel can end up off screen when the window shrinks, but also when the panel
  // itself grows: by expanding, or by typing more lines into the quick-ask bar.
  const sizeObserver = new ResizeObserver(clampToViewport);
  window.addEventListener("resize", clampToViewport);
  watch(panel, observeSize, { immediate: true });
  // Runs when the caller's scope ends: a component unmounts, or a test stops it.
  onScopeDispose(() => {
    window.removeEventListener("resize", clampToViewport);
    sizeObserver.disconnect();
  });

  function observeSize(element: HTMLElement | null): void {
    sizeObserver.disconnect();
    if (element !== null) {
      sizeObserver.observe(element);
    }
  }

  function toggleMode(): void {
    if (mode.value === "docked") {
      mode.value = "floating";
      // The size observer clamps this again once the panel is rendered at its floating size.
      const estimate = minimized.value ? MINIMIZED_SIZE_ESTIMATE : FLOATING_SIZE_ESTIMATE;
      placeAt(defaultFloatingPosition(estimate, viewportSize()));
    } else {
      mode.value = "docked";
      // Docking always opens the full panel, even from the quick-ask bar.
      minimized.value = false;
    }
  }

  function toggleMinimized(): void {
    minimized.value = !minimized.value;
  }

  function onPointerDown(event: PointerEvent): void {
    if (mode.value !== "floating" || event.button !== 0) {
      return;
    }
    // Capture keeps move/up events coming even when the pointer leaves the handle.
    (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
    dragOffset = { x: event.clientX - position.value.x, y: event.clientY - position.value.y };
    dragging.value = true;
    // Stop the browser from selecting text while dragging.
    event.preventDefault();
  }

  function onPointerMove(event: PointerEvent): void {
    if (dragOffset === null) {
      return;
    }
    placeAt(
      clampPanelPosition(
        { x: event.clientX - dragOffset.x, y: event.clientY - dragOffset.y },
        panelSize(),
        viewportSize(),
      ),
    );
  }

  function onPointerUp(event: PointerEvent): void {
    if (dragOffset === null) {
      return;
    }
    dragOffset = null;
    dragging.value = false;
    const handle = event.currentTarget as HTMLElement;
    if (handle.hasPointerCapture(event.pointerId)) {
      handle.releasePointerCapture(event.pointerId);
    }
  }

  function placeAt(point: Point): void {
    anchor = point;
    position.value = point;
  }

  /** Clamps from `anchor`, so the panel returns to its place once it fits there again. */
  function clampToViewport(): void {
    if (mode.value === "floating") {
      position.value = clampPanelPosition(anchor, panelSize(), viewportSize());
    }
  }

  function panelSize(): Size {
    const element = panel.value;
    return element
      ? { width: element.offsetWidth, height: element.offsetHeight }
      : FLOATING_SIZE_ESTIMATE;
  }

  function viewportSize(): Size {
    return { width: window.innerWidth, height: window.innerHeight };
  }

  return {
    mode,
    minimized,
    position,
    dragging,
    toggleMode,
    toggleMinimized,
    onPointerDown,
    onPointerMove,
    onPointerUp,
  };
}
