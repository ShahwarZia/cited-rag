/** Top-left corner of a panel, in CSS pixels from the viewport's top-left. */
export interface Point {
  x: number;
  y: number;
}

export interface Size {
  width: number;
  height: number;
}

/** Gap kept between a floating panel and the viewport edges. */
export const DEFAULT_PANEL_MARGIN = 16;

/**
 * Keep a panel inside the viewport, `margin` pixels from every edge.
 * A panel larger than the viewport is pinned to the top-left margin, so its header (the drag
 * handle) always stays reachable.
 */
export function clampPanelPosition(
  pos: Point,
  panel: Size,
  viewport: Size,
  margin: number = DEFAULT_PANEL_MARGIN,
): Point {
  return {
    x: clampAxis(pos.x, panel.width, viewport.width, margin),
    y: clampAxis(pos.y, panel.height, viewport.height, margin),
  };
}

/** Where a panel first appears when undocked: the bottom-right corner, inside the margin. */
export function defaultFloatingPosition(
  panel: Size,
  viewport: Size,
  margin: number = DEFAULT_PANEL_MARGIN,
): Point {
  return clampPanelPosition(
    { x: viewport.width - panel.width - margin, y: viewport.height - panel.height - margin },
    panel,
    viewport,
    margin,
  );
}

function clampAxis(value: number, panelSize: number, viewportSize: number, margin: number): number {
  const max = viewportSize - panelSize - margin;
  return Math.max(margin, Math.min(value, max));
}
