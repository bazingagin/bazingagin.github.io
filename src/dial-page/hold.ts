// Keeps the reader's place while the dial moves. Text above them grows or shrinks,
// so one block (see pickAnchor) is followed through the change and the page is
// scrolled by however far it drifted, every frame until the animation settles.
import { pickAnchor, restingTop } from '../lib/dial/anchor';
import { isOnScreenAt } from './collect';

/** A little longer than the gates' own transition (--dl-time in dial.css). */
const HOLD_MS = 460;
/** After that time, keep going until the page has stopped moving for this many frames
    (a busy or backgrounded page can run the animation late)... */
const SETTLE_FRAMES = 3;
/** ...but never longer than this, whatever happens. */
const GIVE_UP_MS = 1500;
const MIN_DRIFT_PX = 1;
/** Blocks a place can be held by: the marked ones, and every paragraph-sized piece of a blog post. */
const ANCHOR_SELECTOR = '[data-anchor], .dl-prose > .dz-in > *';
/** How far below the top edge to look for the text being read. */
const READING_PROBE_PX = 24;
/** Signs that the visitor is scrolling themself: let go at once. */
const TAKEOVER_EVENTS = ['wheel', 'touchstart', 'keydown'] as const;

/** Where a block brought into view comes to rest, below the top edge (the blocks' scroll-margin in dial.css). */
const REVEAL_TOP_PX = 16;

export interface PlaceHolder {
  /** Keep the reader's place through a change from one level to another. Call it before the change. */
  readonly hold: (from: number, to: number) => void;
  /** Run `change` (which moves the dial) so that `block` is the thing that stays where it is. */
  readonly keeping: (block: HTMLElement, change: () => void) => void;
  /** Bring a block to the top of the view and keep it there while the page settles around it. */
  readonly bringToTop: (target: HTMLElement) => void;
}

/** A block to follow, and how far below the top of the view to keep it. */
interface Held {
  readonly block: Element;
  readonly top: number;
}

/** Whether the text at the top of the view, the text being read, is still there at level `to`. */
function readingSurvives(scope: HTMLElement, to: number): boolean {
  const box = scope.getBoundingClientRect();
  const under = document.elementFromPoint(box.left + box.width / 2, READING_PROBE_PX);
  return under === null || !scope.contains(under) || isOnScreenAt(under, to);
}

/** The block that keeps the reader's place through a change of level (see pickAnchor), and where to keep it. */
function findAnchor(scope: HTMLElement, from: number, to: number): Held | null {
  const blocks = [...scope.querySelectorAll<HTMLElement>(ANCHOR_SELECTOR)];
  const candidates = blocks.map((block) => ({
    top: block.getBoundingClientRect().top,
    stays: isOnScreenAt(block, from) && isOnScreenAt(block, to),
  }));
  const index = pickAnchor(candidates, { top: 0, bottom: window.innerHeight });
  if (index < 0) return null;
  const change = { compressing: to < from, readingSurvives: readingSurvives(scope, to), revealTop: REVEAL_TOP_PX };
  const top = restingTop(candidates[index].top, change);
  return { block: blocks[index], top };
}

export function createPlaceHolder(scope: HTMLElement): PlaceHolder {
  let generation = 0;
  /** The block the visitor has just clicked, while the change it caused is under way. */
  let chosen: HTMLElement | null = null;
  const release = (): void => {
    generation += 1;
  };
  TAKEOVER_EVENTS.forEach((type) => window.addEventListener(type, release, { passive: true }));

  /** Scroll every frame so that `anchor` stays `top` pixels below the top of the view. */
  const track = (anchor: Element, top: number): void => {
    release();
    const mine = generation;
    const started = performance.now();
    let stillFrames = 0;
    const follow = (): void => {
      if (mine !== generation) return;
      const drift = anchor.getBoundingClientRect().top - top;
      const before = window.scrollY;
      if (Math.abs(drift) >= MIN_DRIFT_PX) window.scrollBy(0, drift);
      // "Still" also covers a page too short to scroll any further: nothing left to do.
      stillFrames = window.scrollY === before ? stillFrames + 1 : 0;
      const elapsed = performance.now() - started;
      const settling = elapsed < HOLD_MS || stillFrames < SETTLE_FRAMES;
      if (settling && elapsed < GIVE_UP_MS) requestAnimationFrame(follow);
    };
    requestAnimationFrame(follow);
  };

  const hold = (from: number, to: number): void => {
    release();
    // A row the visitor clicked is the thing to keep still, as long as it survives the change.
    const clicked = chosen && isOnScreenAt(chosen, to) ? { block: chosen, top: chosen.getBoundingClientRect().top } : null;
    const held: Held | null = clicked ?? findAnchor(scope, from, to);
    if (held) track(held.block, held.top);
  };
  const keeping = (block: HTMLElement, change: () => void): void => {
    chosen = block;
    try {
      change();
    } finally {
      chosen = null;
    }
  };
  return { hold, keeping, bringToTop: (target) => track(target, REVEAL_TOP_PX) };
}
