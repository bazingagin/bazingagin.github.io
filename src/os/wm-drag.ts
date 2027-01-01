// Pointer dragging for window title bars and resize corners.

export interface DragHandlers {
  /** Called once, when the pointer has moved far enough to count as a drag. */
  start?(): void;
  move(dx: number, dy: number, event: PointerEvent): void;
  /** `cancelled` is true when the browser took the pointer away (an interrupted touch). */
  end(cancelled: boolean): void;
}

/** Movement below this is a click, not a drag (px). */
const SLOP = 4;

/**
 * Follow the pointer while it is held down on `handle`. `begin` decides whether
 * a drag may start (return null to ignore it) and supplies what to do with it.
 */
export function trackDrag(handle: HTMLElement, begin: (down: PointerEvent) => DragHandlers | null): void {
  handle.addEventListener('pointerdown', (down) => {
    if (down.button !== 0) return;
    const handlers = begin(down);
    if (!handlers) return;
    // Capture at once: a fast pointer can leave the handle before its first move arrives.
    handle.setPointerCapture(down.pointerId);
    let dragging = false;
    const move = (event: PointerEvent) => {
      const dx = event.clientX - down.clientX;
      const dy = event.clientY - down.clientY;
      if (!dragging && Math.hypot(dx, dy) < SLOP) return;
      if (!dragging) {
        dragging = true;
        handlers.start?.();
      }
      handlers.move(dx, dy, event);
    };
    const end = (event: PointerEvent) => {
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', end);
      handle.removeEventListener('pointercancel', end);
      if (dragging) handlers.end(event.type === 'pointercancel');
    };
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', end);
    handle.addEventListener('pointercancel', end);
  });
}
