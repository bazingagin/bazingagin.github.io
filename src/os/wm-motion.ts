// Window animations (Web Animations API): a window grows out of whatever was
// clicked to open it and shrinks back into its dock chip, instead of popping.

interface Box {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

const GROW_MS = 300;
const SHRINK_MS = 240;
/** With nothing to grow from or shrink to, the move is a short pop in place. */
const POP_MS = 170;
const POP_INSET = 0.05;
const EASE = 'cubic-bezier(0.2, 0.85, 0.25, 1)';
/** Share of a move during which the window is fading. */
const FADE_PART = 0.45;
/** Extra wait before giving up on an animation that never reports back (hidden tab). */
const GRACE_MS = 120;

/** The one grow or shrink animation each window may have running. */
const running = new WeakMap<HTMLElement, Animation>();

export function motionReduced(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Stop a window's grow or shrink animation, leaving it at its resting place. */
export function settle(el: HTMLElement): void {
  running.get(el)?.cancel();
  running.delete(el);
}

function inset(box: Box, share: number): Box {
  return { left: box.left + (box.width * share) / 2, top: box.top + (box.height * share) / 2, width: box.width * (1 - share), height: box.height * (1 - share) };
}

/** The transform that makes `box` cover `target` (windows scale from their top-left corner). */
function towards(box: Box, target: Box): string {
  return `translate(${target.left - box.left}px, ${target.top - box.top}px) scale(${target.width / box.width}, ${target.height / box.height})`;
}

/** Resolves true when the animation ran to the end, false when something newer replaced it. */
function play(el: HTMLElement, keyframes: Keyframe[], duration: number, hold: boolean): Promise<boolean> {
  if (motionReduced() || typeof el.animate !== 'function') return Promise.resolve(true);
  const animation = el.animate(keyframes, { duration, easing: EASE, fill: hold ? 'forwards' : 'none' });
  running.set(el, animation);
  const timedOut = new Promise<boolean>((resolve) => setTimeout(() => resolve(true), duration + GRACE_MS));
  // `finished` rejects when the animation is cancelled; that is expected, not an error.
  const finished = animation.finished.then(
    () => true,
    () => false,
  );
  return Promise.race([finished, timedOut]);
}

/** Grow a window into place from `from` (the thing that was clicked), or pop it in. */
export function growFrom(el: HTMLElement, from: Box | null): Promise<boolean> {
  settle(el);
  const box = el.getBoundingClientRect();
  if (box.width === 0 || box.height === 0) return Promise.resolve(true);
  const start = towards(box, from ?? inset(box, POP_INSET));
  const frames = [{ transform: start, opacity: 0 }, { opacity: 1, offset: FADE_PART }, { transform: 'none', opacity: 1 }];
  return play(el, frames, from ? GROW_MS : POP_MS, false);
}

/** Shrink a window away into `to` (its dock chip), or pop it out. It stays shrunk until settled. */
export function shrinkTo(el: HTMLElement, to: Box | null): Promise<boolean> {
  settle(el);
  const box = el.getBoundingClientRect();
  if (box.width === 0 || box.height === 0) return Promise.resolve(true);
  const end = towards(box, to ?? inset(box, POP_INSET));
  const frames = [{ transform: 'none', opacity: 1 }, { opacity: 1, offset: 1 - FADE_PART }, { transform: end, opacity: 0 }];
  return play(el, frames, to ? SHRINK_MS : POP_MS, true);
}
