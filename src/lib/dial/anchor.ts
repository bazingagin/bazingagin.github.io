// When the dial moves, text above the reader grows or shrinks. To keep their place,
// one block is chosen as an anchor and held at the same height on screen.

export interface AnchorCandidate {
  /** Distance from the top of the viewport, in pixels (negative = above it). */
  readonly top: number;
  /** Shown both before and after the change, so it can be followed through it. */
  readonly stays: boolean;
}

export interface ViewRange {
  readonly top: number;
  readonly bottom: number;
}

const NONE = -1;

/**
 * Index of the block to hold still: the first one that starts inside the view,
 * else the last one above it (the block being read), else -1.
 * `candidates` are in document order.
 */
export function pickAnchor(candidates: readonly AnchorCandidate[], view: ViewRange): number {
  const inView = candidates.findIndex((c) => c.stays && c.top >= view.top && c.top < view.bottom);
  if (inView !== NONE) return inView;
  return candidates.findLastIndex((c) => c.stays && c.top < view.top);
}

export interface RestOptions {
  /** The dial is moving towards "one line": text is being taken away. */
  readonly compressing: boolean;
  /** Whether the text at the top of the view is still there after the change. */
  readonly readingSurvives: boolean;
  /** Where a block brought into view comes to rest, in pixels below the top edge. */
  readonly revealTop: number;
}

/**
 * How far below the top of the view the held block should end up. Normally where it
 * already is. But when the block starts above the view and the text the reader was in
 * (further down the same block) is being folded away, holding it there would leave
 * them looking at whatever came next: bring the block's start into view instead.
 * When the dial is opening, the text that goes is replaced by more text in the same
 * place, so the block stays where it is.
 */
export function restingTop(top: number, options: RestOptions): number {
  return top < 0 && options.compressing && !options.readingSurvives ? options.revealTop : top;
}
