// The note on the flock: why the dial leaves it alone, and the numbers to back it up.
// The stylesheet shows the note while the strip is pointed at; pressing the strip
// (a button, so the keyboard and touch can do it too) pins it open, and opens the
// controls under it (flock-tune.ts). The numbers are measured while the note is up:
// the flock's state, gzipped in the browser.
import { describeFlockState, flockBytes } from '../lib/dial/flock-state';
import { gzipSize } from '../lib/dial/gzip';
import { plural } from '../lib/dial/labels';
import { compressionStats } from '../lib/dial/stats';
import type { FlockView } from './flock';

export interface FlockNoteParts {
  readonly box: HTMLElement;
  readonly button: HTMLButtonElement;
  readonly note: HTMLElement;
  /** Where the measured numbers go. */
  readonly size: HTMLElement;
}

/** How often the numbers are measured again while the note is up. */
const REFRESH_MS = 1000;

async function measure(view: FlockView): Promise<string> {
  const { count } = view.sim.birds;
  const bytes = flockBytes(view.sim.birds);
  try {
    return describeFlockState(count, compressionStats(bytes.length, await gzipSize(bytes)));
  } catch (cause) {
    // No gzip in this browser: say what is known, and why the rest is missing.
    return `${plural(count, 'starling')} · ${cause instanceof Error ? cause.message : String(cause)}`;
  }
}

/**
 * `onPin` is told each time the note is pinned open or let go (the controls under the
 * flock open and close with it).
 */
export function wireFlockNote(parts: FlockNoteParts, view: FlockView, onPin: (open: boolean) => void): void {
  let timer = 0;
  let pointed = false;
  const isUp = (): boolean => pointed || parts.box.hasAttribute('data-open');
  /** Keep the birds from flying behind the note, however tall it is just now. */
  const keepClear = (): void => view.reserve(isUp() ? parts.note.offsetHeight : 0);
  const refresh = (): void => {
    void measure(view).then((text) => {
      parts.size.textContent = text;
      keepClear(); // the numbers may have added a line
    });
  };
  /** While the note can be seen, keep its numbers fresh. */
  const sync = (): void => {
    keepClear();
    if (isUp() && timer === 0) {
      refresh();
      timer = window.setInterval(refresh, REFRESH_MS);
    } else if (!isUp() && timer !== 0) {
      window.clearInterval(timer);
      timer = 0;
    }
  };
  const pin = (open: boolean): void => {
    parts.box.toggleAttribute('data-open', open);
    parts.button.setAttribute('aria-expanded', String(open));
    sync();
    onPin(open);
  };
  parts.button.addEventListener('click', () => pin(!parts.box.hasAttribute('data-open')));
  // Escape closes from anywhere inside: the strip, a slider, a button under it.
  parts.box.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || !parts.box.hasAttribute('data-open')) return;
    // The control that had focus is about to be hidden: hand focus back to the strip.
    parts.button.focus({ preventScroll: true });
    pin(false);
  });
  parts.box.addEventListener('pointerenter', (event) => {
    pointed = event.pointerType === 'mouse';
    sync();
  });
  parts.box.addEventListener('pointerleave', () => {
    pointed = false;
    sync();
  });
}
