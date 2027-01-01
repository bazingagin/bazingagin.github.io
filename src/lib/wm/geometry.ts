// Rectangles in CSS pixels, shared by the window layout code.

export interface Size {
  readonly width: number;
  readonly height: number;
}

export interface Rect extends Size {
  readonly left: number;
  readonly top: number;
}

export function right(rect: Rect): number {
  return rect.left + rect.width;
}

export function bottom(rect: Rect): number {
  return rect.top + rect.height;
}

/** Shared area of two rectangles; touching edges do not count. */
export function overlapArea(a: Rect, b: Rect): number {
  const width = Math.min(right(a), right(b)) - Math.max(a.left, b.left);
  const height = Math.min(bottom(a), bottom(b)) - Math.max(a.top, b.top);
  return width > 0 && height > 0 ? width * height : 0;
}

export function containsPoint(rect: Rect, x: number, y: number): boolean {
  return x >= rect.left && x < right(rect) && y >= rect.top && y < bottom(rect);
}

/**
 * A distance measured on screen inside a box that is drawn at `rendered` px but
 * laid out at `layout` px (a window mid-animation), in layout pixels.
 */
export function unscaled(distance: number, rendered: number, layout: number): number {
  const scale = positive(rendered, 0) / positive(layout, 0);
  return Number.isFinite(scale) && scale > 0 ? distance / scale : distance;
}

/** A usable positive number, or `fallback` for NaN, infinity, zero and negatives. */
export function positive(value: number, fallback: number): number {
  return Number.isFinite(value) && value > 0 ? value : fallback;
}
