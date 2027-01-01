// The window layouts a visitor can choose between, in the order the menu-bar
// button steps through them.
//   single — one window at a time; opening another replaces it.
//   tile   — windows sit side by side and make room for each other.
//   float  — free windows you drag and resize.

export const LAYOUT_MODES = ['single', 'tile', 'float'] as const;
export type LayoutMode = (typeof LAYOUT_MODES)[number];

export const DEFAULT_LAYOUT: LayoutMode = 'single';

function isLayout(value: unknown): value is LayoutMode {
  return typeof value === 'string' && (LAYOUT_MODES as readonly string[]).includes(value);
}

/** A stored choice read back: anything that is not a layout becomes the default. */
export function parseLayout(value: unknown): LayoutMode {
  return isLayout(value) ? value : DEFAULT_LAYOUT;
}

/** The layout the menu-bar button switches to from `mode`. */
export function nextLayout(mode: LayoutMode): LayoutMode {
  return LAYOUT_MODES[(LAYOUT_MODES.indexOf(mode) + 1) % LAYOUT_MODES.length];
}

/** Whether opening a window in this layout puts the others away. */
export function showsOneWindow(mode: LayoutMode): boolean {
  return mode === 'single';
}
