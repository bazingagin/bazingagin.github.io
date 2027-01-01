import { describe, expect, it } from 'vitest';
import { pickAnchor, restingTop, type AnchorCandidate } from './anchor';

const at = (top: number, stays = true): AnchorCandidate => ({ top, stays });
const VIEW = { top: 0, bottom: 800 };

describe('pickAnchor', () => {
  it('picks the first block that starts inside the view', () => {
    expect(pickAnchor([at(-900), at(-40), at(120), at(500)], VIEW)).toBe(2);
  });

  it('skips blocks that will not be there after the change', () => {
    expect(pickAnchor([at(-40), at(120, false), at(500)], VIEW)).toBe(2);
  });

  it('falls back to the last block above the view', () => {
    expect(pickAnchor([at(-900), at(-40), at(1200)], VIEW)).toBe(1);
  });

  it('has no anchor when nothing stays', () => {
    expect(pickAnchor([at(10, false)], VIEW)).toBe(-1);
    expect(pickAnchor([], VIEW)).toBe(-1);
  });

  it('counts a block exactly at the top edge as inside', () => {
    expect(pickAnchor([at(0), at(300)], VIEW)).toBe(0);
  });
});

describe('restingTop', () => {
  const REVEAL = 16;
  const folding = { compressing: true, readingSurvives: false, revealTop: REVEAL };

  it('leaves a block that starts inside the view where it is', () => {
    expect(restingTop(120, folding)).toBe(120);
    expect(restingTop(120, { ...folding, readingSurvives: true })).toBe(120);
  });

  it('brings a block from above the view down to the top when the text being read is folded away', () => {
    expect(restingTop(-1800, folding)).toBe(REVEAL);
  });

  it('leaves a block above the view alone when the text being read stays', () => {
    expect(restingTop(-1800, { ...folding, readingSurvives: true })).toBe(-1800);
  });

  it('leaves a block above the view alone when the dial is opening: new text takes the place of the old', () => {
    expect(restingTop(-1800, { ...folding, compressing: false })).toBe(-1800);
  });

  it('does not push down a block that is already just under the top edge', () => {
    expect(restingTop(4, folding)).toBe(4);
  });
});
