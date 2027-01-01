// Tiny DOM helpers (no framework).
import { unscaled } from '../lib/wm/geometry';

type Child = Node | string;

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, children: readonly Child[] = []): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

export function readJson<T>(id: string): T | null {
  const node = document.getElementById(id);
  if (!node?.textContent) return null;
  try {
    return JSON.parse(node.textContent) as T;
  } catch (cause) {
    console.error(`GinOS: could not read #${id}`, cause);
    return null;
  }
}

/** localStorage that never throws (private mode, blocked storage). */
export const store = {
  get(key: string): string | null {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {
      /* preference simply is not remembered */
    }
  },
};

export function isSmallScreen(): boolean {
  return window.matchMedia('(max-width: 720px)').matches;
}

/**
 * Scroll `target` to the top of the nearest window body (or the page, outside
 * GinOS). Avoids scrollIntoView, which would also scroll the fixed desktop.
 */
export function scrollWithin(target: HTMLElement, pad = 12): void {
  const container = target.closest<HTMLElement>('.win-body, .fp-sheet-body');
  if (!container) {
    target.scrollIntoView({ block: 'start' });
    return;
  }
  // The window may be mid-animation (drawn smaller than it is laid out), so undo its scale.
  const box = container.getBoundingClientRect();
  container.scrollTop += unscaled(target.getBoundingClientRect().top - box.top, box.height, container.offsetHeight) - pad;
}
