// The order windows are tiled in: the first is the main window, the rest sit
// beside it from top to bottom. Every function returns a new list.

export type IsReader = (id: string) => boolean;

/** Keep a reading window in the main spot whenever one is open. */
function readerFirst(order: readonly string[], isReader: IsReader): string[] {
  const reader = order.find(isReader);
  if (!reader || order[0] === reader) return [...order];
  return [reader, ...order.filter((id) => id !== reader)];
}

/**
 * The order after `id` is opened (or asked for again). A reading window becomes
 * the main one; a small utility slots in beside the main window instead.
 */
export function withOpened(order: readonly string[], id: string, isReader: IsReader): string[] {
  const rest = order.filter((other) => other !== id);
  const takesMain = isReader(id) || rest.length === 0 || !isReader(rest[0]);
  return takesMain ? [id, ...rest] : [rest[0], id, ...rest.slice(1)];
}

/**
 * The order after `id` is closed or put away. Only when the main window itself
 * goes does a reading window step up; otherwise the arrangement (which the
 * visitor may have made by dragging) is left as it is.
 */
export function without(order: readonly string[], id: string, isReader: IsReader): string[] {
  const rest = order.filter((other) => other !== id);
  return order[0] === id ? readerFirst(rest, isReader) : rest;
}

/** The order with `a` and `b` trading places. */
export function swapped(order: readonly string[], a: string, b: string): string[] {
  if (a === b || !order.includes(a) || !order.includes(b)) return [...order];
  return order.map((id) => (id === a ? b : id === b ? a : id));
}

/**
 * The order with `id` guaranteed a place on screen when only the first `room`
 * windows fit: it takes the last visible slot and the others move down.
 */
export function keptInView(order: readonly string[], id: string, room: number): string[] {
  const index = order.indexOf(id);
  if (index < 0 || index < room) return [...order];
  const rest = order.filter((other) => other !== id);
  const slot = Math.max(0, room - 1);
  return [...rest.slice(0, slot), id, ...rest.slice(slot)];
}
