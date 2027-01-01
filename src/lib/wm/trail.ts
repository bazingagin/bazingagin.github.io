// Which window each window was opened from, so that closing a post can lead
// back to the list it was picked from. Every function returns a new map.

/** Window id → the id of the window it was opened from. */
export type Openers = ReadonlyMap<string, string>;

/** Whether closing `from`, then the window that leads back to, and so on, arrives at `id`. */
function leadsBackTo(openers: Openers, from: string, id: string, steps = openers.size): boolean {
  if (from === id) return true;
  const next = openers.get(from);
  return next !== undefined && steps > 0 && leadsBackTo(openers, next, id, steps - 1);
}

/**
 * `openers` after `id` was opened from the window `opener`, or from the desktop
 * (null), which forgets where it came from. A link that leads back to a window
 * the opener itself came from is not a new step, so the trail never loops.
 */
export function withOpener(openers: Openers, id: string, opener: string | null): Openers {
  if (opener === null) return openers.has(id) ? new Map([...openers].filter(([child]) => child !== id)) : openers;
  if (leadsBackTo(openers, opener, id)) return openers;
  return new Map([...[...openers].filter(([child]) => child !== id), [id, opener]]);
}

/** `openers` after window `id` was closed: nothing leads to it or from it any more. */
export function withoutWindow(openers: Openers, id: string): Openers {
  return new Map([...openers].filter(([child, parent]) => child !== id && parent !== id));
}

/** The window to show when `id` closes: the one it was opened from, if that is still open. */
export function returnTarget(openers: Openers, id: string, isOpen: (id: string) => boolean): string | null {
  const opener = openers.get(id);
  return opener !== undefined && isOpen(opener) ? opener : null;
}
