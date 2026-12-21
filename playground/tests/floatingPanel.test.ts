import { describe, expect, it } from "vitest";

import {
  DEFAULT_PANEL_MARGIN,
  clampPanelPosition,
  defaultFloatingPosition,
} from "../app/utils/floatingPanel";

const PANEL = { width: 300, height: 200 };
const VIEWPORT = { width: 1000, height: 800 };
const MARGIN = 10;

describe("clampPanelPosition", () => {
  it("leaves a position inside the viewport unchanged", () => {
    expect(clampPanelPosition({ x: 100, y: 120 }, PANEL, VIEWPORT, MARGIN)).toEqual({
      x: 100,
      y: 120,
    });
  });

  it("clamps the left and top edges to the margin", () => {
    expect(clampPanelPosition({ x: -50, y: -80 }, PANEL, VIEWPORT, MARGIN)).toEqual({
      x: 10,
      y: 10,
    });
  });

  it("clamps the right and bottom edges so the panel stays inside", () => {
    expect(clampPanelPosition({ x: 5000, y: 5000 }, PANEL, VIEWPORT, MARGIN)).toEqual({
      x: 1000 - 300 - 10,
      y: 800 - 200 - 10,
    });
  });

  it("pins a panel larger than the viewport to the top-left margin", () => {
    const small = { width: 200, height: 100 };
    expect(clampPanelPosition({ x: 500, y: 500 }, PANEL, small, MARGIN)).toEqual({
      x: 10,
      y: 10,
    });
    expect(clampPanelPosition({ x: -500, y: -500 }, PANEL, small, MARGIN)).toEqual({
      x: 10,
      y: 10,
    });
  });

  it("uses the default margin when none is given", () => {
    expect(clampPanelPosition({ x: -1, y: -1 }, PANEL, VIEWPORT)).toEqual({
      x: DEFAULT_PANEL_MARGIN,
      y: DEFAULT_PANEL_MARGIN,
    });
  });
});

describe("defaultFloatingPosition", () => {
  it("places the panel in the bottom-right corner inside the margin", () => {
    expect(defaultFloatingPosition(PANEL, VIEWPORT, MARGIN)).toEqual({ x: 690, y: 590 });
    expect(defaultFloatingPosition(PANEL, VIEWPORT)).toEqual({
      x: 1000 - 300 - DEFAULT_PANEL_MARGIN,
      y: 800 - 200 - DEFAULT_PANEL_MARGIN,
    });
  });

  it("stays on screen in a viewport smaller than the panel", () => {
    expect(defaultFloatingPosition(PANEL, { width: 100, height: 50 }, MARGIN)).toEqual({
      x: 10,
      y: 10,
    });
  });
});
