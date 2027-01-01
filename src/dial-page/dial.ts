// The dial itself: one native range input. Its value lives in <html data-level>
// (which the stylesheet reads) and in the URL hash (so a setting can be linked).
import { LEVELS, MAX_LEVEL, clampLevel, describeLevel, levelAfterHashChange, levelHash, parseLevelHash } from '../lib/dial/levels';
import { isOnScreenAt } from './collect';

export interface DialParts {
  readonly root: HTMLElement;
  readonly input: HTMLInputElement;
  readonly keeps: HTMLElement;
  /** The marks under the dial: plain links to each level's hash. */
  readonly stops: readonly HTMLAnchorElement[];
}

export interface DialHooks {
  /** Called just before the page changes, while the old layout can still be measured. */
  readonly before: (from: number, to: number) => void;
  readonly after: (level: number) => void;
  /** Called when the URL links to a block that had to be unfolded: bring it into view. */
  readonly reveal: (target: HTMLElement) => void;
}

/**
 * Who moved the dial: the visitor at the dial itself, the visitor by clicking something
 * in the page, the URL, or the opening animation. The visitor's own moves are written
 * to the URL; a move made from the page also lights up the stop it landed on.
 */
export type DialSource = 'visitor' | 'page' | 'url' | 'intro';
const WRITTEN_TO_URL: ReadonlySet<DialSource> = new Set(['visitor', 'page']);

export interface Dial {
  readonly level: () => number;
  readonly set: (level: number, source: DialSource) => void;
}

function paint(parts: DialParts, level: number): void {
  parts.root.dataset.level = String(level);
  parts.input.value = String(level);
  parts.input.setAttribute('aria-valuetext', describeLevel(level));
  // Each page says in its own words what a level keeps (on the stops, see Panel.astro).
  parts.keeps.textContent = parts.stops[level]?.dataset.keeps ?? LEVELS[level].keeps;
  parts.stops.forEach((stop, index) => {
    if (index === level) stop.setAttribute('aria-current', 'true');
    else stop.removeAttribute('aria-current');
  });
}

/** Draw the eye to where the dial has gone (dial.css animates [data-arrived]). */
function flash(stop: HTMLElement | undefined): void {
  if (!stop) return;
  delete stop.dataset.arrived;
  // Reading the width makes the browser notice the attribute went away, so an
  // animation that is still running starts again.
  void stop.offsetWidth;
  stop.dataset.arrived = '';
}

/** If the focused element has just been folded away (a link that changed the level), hand focus to the dial. */
function rescueFocus(parts: DialParts, level: number): void {
  const focused = document.activeElement;
  if (!(focused instanceof HTMLElement) || focused === document.body || isOnScreenAt(focused, level)) return;
  parts.input.focus({ preventScroll: true });
}

/** The block a hash links to (#paper-…), if it is folded away at this level. A hash that names a level links to no block. */
function foldedTarget(hash: string, level: number): HTMLElement | null {
  if (parseLevelHash(hash) !== null) return null;
  const id = hash.replace(/^#/, '');
  const target = id === '' ? null : document.getElementById(id);
  return target && !isOnScreenAt(target, level) ? target : null;
}

export function createDial(parts: DialParts, hooks: DialHooks): Dial {
  // The inline script in the page head has already set data-level from the URL.
  let current = clampLevel(Number(parts.root.dataset.level));
  const set = (next: number, source: DialSource): void => {
    const level = clampLevel(next);
    if (level === current) return;
    hooks.before(current, level);
    current = level;
    paint(parts, level);
    rescueFocus(parts, level);
    if (WRITTEN_TO_URL.has(source)) history.replaceState(null, '', levelHash(level));
    if (source === 'page') flash(parts.stops[level]);
    hooks.after(level);
  };
  paint(parts, current);
  parts.stops.forEach((stop) => stop.addEventListener('animationend', () => delete stop.dataset.arrived));
  parts.input.addEventListener('input', () => set(Number(parts.input.value), 'visitor'));
  // Covers the stops beside the dial, links inside the text ("7 more papers at full
  // text"), the back button and hand-edited URLs. A link to a block that is folded
  // away opens the dial all the way, so the block exists, and goes to it.
  window.addEventListener('hashchange', () => {
    const folded = foldedTarget(location.hash, current);
    set(folded ? MAX_LEVEL : levelAfterHashChange(location.hash, current), 'url');
    if (folded) hooks.reveal(folded);
  });
  return { level: () => current, set };
}
