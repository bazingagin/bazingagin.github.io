// Where a new free-floating window goes: the spot that covers the least of the
// windows already open, instead of a fixed diagonal pile.
import { overlapArea, positive, type Rect, type Size } from './geometry';

/** Grid the candidate spots are tried on (px). */
const STEP = 24;
/** Offset used when a window would land exactly on another one (px). */
const CASCADE = 30;
/** Size used when a window does not say how big it wants to be. */
const FALLBACK: Size = { width: 480, height: 320 };
const MIN_VISIBLE: Size = { width: 280, height: 180 };
/** Tie-break weight: among equally free spots, prefer the one nearest the top-left. */
const NEARNESS = 1e-3;

function steps(room: number): number[] {
  const count = Math.floor(room / STEP);
  const points = Array.from({ length: count + 1 }, (_, i) => i * STEP);
  return points[points.length - 1] === room ? points : [...points, room];
}

function landsOn(spot: Rect, others: readonly Rect[]): boolean {
  return others.some((other) => Math.abs(other.left - spot.left) < CASCADE / 2 && Math.abs(other.top - spot.top) < CASCADE / 2);
}

/** Step a window down and right so the title bar underneath stays in reach, shrinking it to stay in the area. */
function nudged(spot: Rect, area: Rect): Rect {
  const left = spot.left + CASCADE;
  const top = spot.top + CASCADE;
  return {
    left,
    top,
    width: Math.max(MIN_VISIBLE.width, Math.min(spot.width, area.left + area.width - left)),
    height: Math.max(MIN_VISIBLE.height, Math.min(spot.height, area.top + area.height - top)),
  };
}

export function placeFloating(existing: readonly Rect[], size: Size, area: Rect): Rect {
  const width = Math.min(positive(size.width, FALLBACK.width), area.width);
  const height = Math.min(positive(size.height, FALLBACK.height), area.height);
  let best: Rect = { left: area.left, top: area.top, width, height };
  let bestScore = Number.POSITIVE_INFINITY;
  for (const dy of steps(area.height - height)) {
    for (const dx of steps(area.width - width)) {
      const spot: Rect = { left: area.left + dx, top: area.top + dy, width, height };
      const covered = existing.reduce((sum, other) => sum + overlapArea(spot, other), 0);
      const score = covered + NEARNESS * (dx + dy);
      if (score < bestScore) {
        best = spot;
        bestScore = score;
      }
    }
  }
  // A full desk can leave no better spot than exactly on top of another window.
  for (let tries = 0; tries < existing.length && landsOn(best, existing); tries++) best = nudged(best, area);
  return best;
}
