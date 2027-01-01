// Free-floating windows: dragging, resizing, zooming, and keeping them within reach.
import type { Rect } from '../lib/wm/geometry';
import type { DragHandlers } from './wm-drag';

export const EDGE = 8;
/** Windows stop short of the dock so its chips stay reachable (px). */
export const DOCK_SPACE = 58;
const MIN_W = 280;
const MIN_H = 180;
/** How much of a dragged window must stay on the desktop: its left part, and its title bar. */
const KEEP_LEFT = 80;
const KEEP_RIGHT = 60;
const KEEP_TOP = 32;

export const px = (value: number): string => `${value}px`;
export const boxOf = (el: HTMLElement): Rect => ({ left: el.offsetLeft, top: el.offsetTop, width: el.offsetWidth, height: el.offsetHeight });
const clamp = (value: number, low: number, high: number): number => Math.min(Math.max(value, low), Math.max(low, high));

export function dragFloating(el: HTMLElement, layer: HTMLElement): DragHandlers {
  const start = boxOf(el);
  return {
    start: () => el.classList.add('is-dragging'),
    move: (dx, dy) => {
      el.style.left = px(clamp(start.left + dx, KEEP_LEFT - start.width, layer.clientWidth - KEEP_RIGHT));
      el.style.top = px(clamp(start.top + dy, 0, layer.clientHeight - KEEP_TOP));
    },
    end: () => el.classList.remove('is-dragging'),
  };
}

export function resizeFloating(el: HTMLElement, layer: HTMLElement): DragHandlers {
  const start = boxOf(el);
  return {
    start: () => el.classList.add('is-dragging'),
    move: (dx, dy) => {
      el.style.width = px(clamp(start.width + dx, MIN_W, layer.clientWidth - start.left));
      el.style.height = px(clamp(start.height + dy, MIN_H, layer.clientHeight - start.top));
    },
    end: () => el.classList.remove('is-dragging'),
  };
}

/** The space a zoomed floating window fills: the whole desktop above the dock. */
export function zoomedRect(layer: HTMLElement): Rect {
  return { left: EDGE, top: EDGE, width: layer.clientWidth - EDGE * 2, height: layer.clientHeight - EDGE - DOCK_SPACE };
}

/** After the browser window shrinks, pull a stray window back within reach. */
export function pullWithinReach(el: HTMLElement, layer: HTMLElement): void {
  el.style.left = px(Math.min(el.offsetLeft, layer.clientWidth - KEEP_RIGHT));
  el.style.top = px(Math.min(el.offsetTop, layer.clientHeight - KEEP_TOP));
}
