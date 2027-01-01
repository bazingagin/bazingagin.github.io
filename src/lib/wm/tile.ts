// Tiling layout: one main window on the left and the others in a column beside
// it, so windows never pile up on top of each other. Pure geometry, no DOM.
import { positive, type Rect, type Size } from './geometry';

export interface TileWindow extends Size {
  readonly id: string;
  /** A reading window may grow past its preferred size; a utility keeps it. */
  readonly grow: boolean;
}

export interface TileOptions {
  /** Space between tiles (px). Wider than a window's drop shadow. */
  readonly gap: number;
  readonly minWidth: number;
  readonly minHeight: number;
  /** How far a reading window may grow, as a multiple of its preferred size. */
  readonly growWidth: number;
  readonly growHeight: number;
  /** Most windows in the side column, however tall the screen. */
  readonly maxStack: number;
  /** A window to give the whole area to (zoom); the others wait their turn. */
  readonly solo?: string | null;
}

export interface TileResult {
  readonly rects: ReadonlyMap<string, Rect>;
  /** Windows there was no room for, in order. */
  readonly overflow: readonly string[];
}

// minHeight decides how many windows share the side column: two on a laptop, three on a tall monitor.
export const DEFAULT_TILE: TileOptions = { gap: 16, minWidth: 340, minHeight: 270, growWidth: 1.25, growHeight: 1.5, maxStack: 3 };

/**
 * Share `available` between requests: small requests are met in full, and the
 * ones that are too big split what is left evenly ("water-filling").
 */
export function fillShares(desired: readonly number[], available: number): number[] {
  const shares = desired.map(() => 0);
  const smallestFirst = desired.map((want, index) => ({ want, index })).sort((a, b) => a.want - b.want);
  let left = Math.max(0, available);
  smallestFirst.forEach(({ want, index }, done) => {
    const share = Math.floor(Math.min(Math.max(0, want), left / (desired.length - done)));
    shares[index] = share;
    left -= share;
  });
  return shares;
}

/** How many windows fit in the side column of an area this size. */
export function stackCapacity(area: Size, options: TileOptions = DEFAULT_TILE): number {
  const { gap, minWidth, minHeight, maxStack } = options;
  if (area.width < minWidth * 2 + gap) return 0;
  const rows = Math.floor((area.height + gap) / (minHeight + gap));
  return Math.min(maxStack, Math.max(1, rows));
}

/** The size a window would like: preferred, or grown if it is a reading window. */
function wanted(win: TileWindow, options: TileOptions): Size {
  const width = Math.max(options.minWidth, positive(win.width, options.minWidth));
  const height = Math.max(options.minHeight, positive(win.height, options.minHeight));
  return win.grow ? { width: Math.round(width * options.growWidth), height: Math.round(height * options.growHeight) } : { width, height };
}

/** Widths of the main and side columns, shrunk in proportion if they do not fit. */
function columnWidths(main: TileWindow, stack: readonly TileWindow[], area: Size, options: TileOptions): readonly [number, number] {
  const mainWant = wanted(main, options).width;
  // Side windows are not grown: the main window is the one being read.
  const sideWant = Math.max(...stack.map((win) => Math.max(options.minWidth, positive(win.width, options.minWidth))));
  const room = area.width - options.gap;
  if (mainWant + sideWant <= room) return [mainWant, sideWant];
  const fair = Math.round((room * mainWant) / (mainWant + sideWant));
  const mainWidth = Math.min(Math.max(fair, options.minWidth), room - options.minWidth);
  return [mainWidth, room - mainWidth];
}

function single(win: TileWindow, area: Rect, options: TileOptions): Rect {
  const want = wanted(win, options);
  const width = Math.min(want.width, area.width);
  const height = Math.min(want.height, area.height);
  return { left: area.left + Math.floor((area.width - width) / 2), top: area.top + Math.floor((area.height - height) / 2), width, height };
}

function columns(main: TileWindow, stack: readonly TileWindow[], area: Rect, options: TileOptions): Map<string, Rect> {
  const [mainWidth, sideWidth] = columnWidths(main, stack, area, options);
  const gaps = options.gap * (stack.length - 1);
  // Reading windows stretch so the two columns end level; the tallest window's limit caps how far.
  const limit = Math.min(area.height, Math.max(...[main, ...stack].map((win) => wanted(win, options).height)));
  const heights = fillShares(
    stack.map((win) => (win.grow ? limit : wanted(win, options).height)),
    area.height - gaps,
  );
  const sideHeight = heights.reduce((sum, height) => sum + height, 0) + gaps;
  const mainWant = wanted(main, options).height;
  const mainHeight = Math.min(main.grow ? Math.max(mainWant, sideHeight) : mainWant, area.height);
  const left = area.left + Math.floor((area.width - mainWidth - options.gap - sideWidth) / 2);
  const top = area.top + Math.floor((area.height - Math.max(mainHeight, sideHeight)) / 2);

  const rects = new Map<string, Rect>([[main.id, { left, top, width: mainWidth, height: mainHeight }]]);
  let nextTop = top;
  stack.forEach((win, i) => {
    rects.set(win.id, { left: left + mainWidth + options.gap, top: nextTop, width: sideWidth, height: heights[i] });
    nextTop += heights[i] + options.gap;
  });
  return rects;
}

/**
 * Lay out `windows` (main first) inside `area`. Windows that do not fit are
 * returned in `overflow` rather than squeezed or piled up.
 */
export function tileLayout(windows: readonly TileWindow[], area: Rect, options: TileOptions = DEFAULT_TILE): TileResult {
  const ids = windows.map((win) => win.id);
  if (windows.length === 0) return { rects: new Map(), overflow: [] };
  if (positive(area.width, 0) === 0 || positive(area.height, 0) === 0) return { rects: new Map(), overflow: ids };

  const solo = options.solo ? windows.find((win) => win.id === options.solo) : undefined;
  if (solo) return { rects: new Map([[solo.id, { ...area }]]), overflow: ids.filter((id) => id !== solo.id) };

  const shown = windows.slice(0, 1 + stackCapacity(area, options));
  const [main, ...stack] = shown;
  const rects = stack.length === 0 ? new Map([[main.id, single(main, area, options)]]) : columns(main, stack, area, options);
  return { rects, overflow: ids.slice(shown.length) };
}
