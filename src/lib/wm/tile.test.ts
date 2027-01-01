import { describe, expect, it } from 'vitest';
import { bottom, overlapArea, right, type Rect } from './geometry';
import { DEFAULT_TILE, fillShares, stackCapacity, tileLayout, type TileWindow } from './tile';

const LAPTOP: Rect = { left: 124, top: 14, width: 1300, height: 780 };
const reader = (id: string, width = 620, height = 600): TileWindow => ({ id, width, height, grow: true });
const utility = (id: string, width = 460, height = 330): TileWindow => ({ id, width, height, grow: false });
const { gap, minWidth, minHeight } = DEFAULT_TILE;

function rectOf(result: ReturnType<typeof tileLayout>, id: string): Rect {
  const rect = result.rects.get(id);
  if (!rect) throw new Error(`no tile for ${id}`);
  return rect;
}

function expectTidy(result: ReturnType<typeof tileLayout>, area: Rect): void {
  const rects = [...result.rects.values()];
  for (const r of rects) {
    expect(r.left).toBeGreaterThanOrEqual(area.left);
    expect(r.top).toBeGreaterThanOrEqual(area.top);
    expect(right(r)).toBeLessThanOrEqual(right(area));
    expect(bottom(r)).toBeLessThanOrEqual(bottom(area));
    for (const value of [r.left, r.top, r.width, r.height]) expect(Number.isInteger(value)).toBe(true);
  }
  rects.forEach((a, i) => rects.slice(i + 1).forEach((b) => expect(overlapArea(a, b)).toBe(0)));
}

describe('fillShares', () => {
  it('gives everyone what they ask for when there is room', () => {
    expect(fillShares([100, 200], 400)).toEqual([100, 200]);
  });

  it('lets small requests keep their size and splits the rest between the big ones', () => {
    expect(fillShares([900, 330], 788)).toEqual([458, 330]);
    expect(fillShares([900, 900, 200], 800)).toEqual([300, 300, 200]);
  });

  it('splits evenly when every request is too big', () => {
    expect(fillShares([900, 900], 600)).toEqual([300, 300]);
  });

  it('never hands out more than is available, or a negative share', () => {
    const shares = fillShares([500, 10, 700, 320], 901);
    expect(shares.reduce((sum, s) => sum + s, 0)).toBeLessThanOrEqual(901);
    expect(fillShares([100, 100], -50)).toEqual([0, 0]);
    expect(fillShares([], 500)).toEqual([]);
  });
});

describe('stackCapacity', () => {
  it('is zero when there is no room for a second column', () => {
    expect(stackCapacity({ width: minWidth * 2 + gap - 1, height: 900 })).toBe(0);
  });

  it('grows with the height, up to the cap', () => {
    expect(stackCapacity({ width: 1300, height: minHeight })).toBe(1);
    expect(stackCapacity({ width: 1300, height: minHeight * 2 + gap })).toBe(2);
    expect(stackCapacity({ width: 1300, height: 5000 })).toBe(DEFAULT_TILE.maxStack);
  });
});

describe('tileLayout', () => {
  it('places nothing when nothing is open', () => {
    const result = tileLayout([], LAPTOP);
    expect(result.rects.size).toBe(0);
    expect(result.overflow).toEqual([]);
  });

  it('centres a single reading window and lets it grow a little', () => {
    const result = tileLayout([reader('about')], LAPTOP);
    const r = rectOf(result, 'about');
    expect(r.width).toBe(Math.round(620 * DEFAULT_TILE.growWidth));
    expect(r.height).toBe(LAPTOP.height);
    expect(Math.abs(r.left - LAPTOP.left - (right(LAPTOP) - right(r)))).toBeLessThanOrEqual(1);
    expectTidy(result, LAPTOP);
  });

  it('caps how tall a reading window grows on a very tall screen', () => {
    const tall: Rect = { ...LAPTOP, height: 2000 };
    const r = rectOf(tileLayout([reader('about')], tall), 'about');
    expect(r.height).toBe(Math.round(600 * DEFAULT_TILE.growHeight));
    expect(Math.abs(r.top - tall.top - (bottom(tall) - bottom(r)))).toBeLessThanOrEqual(1);
  });

  it('keeps a small utility window at its natural size, centred', () => {
    const r = rectOf(tileLayout([utility('contact')], LAPTOP), 'contact');
    expect(r.width).toBe(460);
    expect(r.height).toBe(330);
  });

  it('puts two windows side by side: main on the left, the other beside it', () => {
    const result = tileLayout([reader('papers', 700, 620), reader('about')], LAPTOP);
    const main = rectOf(result, 'papers');
    const side = rectOf(result, 'about');
    expect(side.left).toBe(right(main) + gap);
    expect(side.top).toBe(main.top);
    expect(main.width).toBeGreaterThan(side.width);
    expectTidy(result, LAPTOP);
  });

  it('stacks further windows in the side column, sharing its height', () => {
    const result = tileLayout([reader('papers', 700, 620), reader('about'), reader('terminal', 640, 420)], LAPTOP);
    const about = rectOf(result, 'about');
    const term = rectOf(result, 'terminal');
    expect(term.left).toBe(about.left);
    expect(term.width).toBe(about.width);
    expect(term.top).toBe(bottom(about) + gap);
    expect(result.overflow).toEqual([]);
    expectTidy(result, LAPTOP);
  });

  it('makes a main reading window as tall as the column beside it, so the block is one tidy rectangle', () => {
    const result = tileLayout([reader('terminal', 640, 420), reader('papers', 700, 620), reader('about')], LAPTOP);
    const main = rectOf(result, 'terminal');
    expect(main.height).toBe(bottom(rectOf(result, 'about')) - rectOf(result, 'papers').top);
    expect(main.height).toBeGreaterThan(Math.round(420 * DEFAULT_TILE.growHeight));
  });

  it('lets a lone reading window beside the main one fill its column, so both end level', () => {
    const result = tileLayout([reader('papers', 700, 620), reader('terminal', 640, 420)], LAPTOP);
    expect(rectOf(result, 'terminal').height).toBe(LAPTOP.height);
    expect(rectOf(result, 'papers').height).toBe(LAPTOP.height);
  });

  it('stops growing at the tallest window\'s limit on a very tall screen', () => {
    const tall: Rect = { ...LAPTOP, height: 2000 };
    const result = tileLayout([reader('papers', 700, 620), reader('terminal', 640, 420)], tall);
    const limit = Math.round(620 * DEFAULT_TILE.growHeight);
    expect(rectOf(result, 'papers').height).toBe(limit);
    expect(rectOf(result, 'terminal').height).toBe(limit);
    expectTidy(result, tall);
  });

  it('leaves a main utility at its natural height even beside a tall column', () => {
    const result = tileLayout([utility('contact'), utility('flock', 400, 600)], LAPTOP);
    expect(rectOf(result, 'contact').height).toBe(330);
    expect(rectOf(result, 'flock').height).toBe(600);
  });

  it('lets a small utility keep its height while a reader takes the rest of the column', () => {
    const result = tileLayout([reader('papers', 700, 620), reader('about'), utility('contact')], LAPTOP);
    expect(rectOf(result, 'contact').height).toBe(330);
    expect(rectOf(result, 'about').height).toBe(LAPTOP.height - gap - 330);
    expectTidy(result, LAPTOP);
  });

  it('does not stretch across a very wide screen; the block stays centred', () => {
    const wide: Rect = { left: 124, top: 14, width: 3000, height: 900 };
    const result = tileLayout([reader('papers', 700, 620), reader('about')], wide);
    const main = rectOf(result, 'papers');
    const side = rectOf(result, 'about');
    expect(main.width).toBe(Math.round(700 * DEFAULT_TILE.growWidth));
    expect(side.width).toBe(620);
    expect(Math.abs(main.left - wide.left - (right(wide) - right(side)))).toBeLessThanOrEqual(1);
  });

  it('shrinks both columns in proportion when they do not fit', () => {
    const snug: Rect = { left: 124, top: 14, width: 900, height: 700 };
    const result = tileLayout([reader('papers', 700, 620), reader('about')], snug);
    expect(rectOf(result, 'papers').width + gap + rectOf(result, 'about').width).toBe(900);
    expect(rectOf(result, 'about').width).toBeGreaterThanOrEqual(minWidth);
    expectTidy(result, snug);
  });

  it('reports the windows that do not fit, oldest last in the order', () => {
    const many = ['a', 'b', 'c', 'd', 'e', 'f'].map((id) => reader(id));
    const result = tileLayout(many, LAPTOP);
    const shown = 1 + stackCapacity(LAPTOP);
    expect([...result.rects.keys()]).toEqual(many.slice(0, shown).map((w) => w.id));
    expect(result.overflow).toEqual(many.slice(shown).map((w) => w.id));
    expectTidy(result, LAPTOP);
  });

  it('shows only the main window when there is no room for two columns', () => {
    const narrow: Rect = { left: 8, top: 14, width: 600, height: 700 };
    const result = tileLayout([reader('papers', 700, 620), reader('about')], narrow);
    expect([...result.rects.keys()]).toEqual(['papers']);
    expect(rectOf(result, 'papers').width).toBe(600);
    expect(result.overflow).toEqual(['about']);
  });

  it('gives one window the whole area when asked to (zoom)', () => {
    const result = tileLayout([reader('about'), reader('papers')], LAPTOP, { ...DEFAULT_TILE, solo: 'papers' });
    expect(rectOf(result, 'papers')).toEqual(LAPTOP);
    expect(result.overflow).toEqual(['about']);
  });

  it('ignores a zoom request for a window that is not there', () => {
    const result = tileLayout([reader('about')], LAPTOP, { ...DEFAULT_TILE, solo: 'ghost' });
    expect(result.rects.has('about')).toBe(true);
    expect(result.overflow).toEqual([]);
  });

  it('survives areas and sizes that make no sense', () => {
    const none = tileLayout([reader('about')], { left: 0, top: 0, width: 0, height: 0 });
    expect(none.rects.size).toBe(0);
    expect(none.overflow).toEqual(['about']);
    const odd = tileLayout([{ id: 'x', width: Number.NaN, height: -5, grow: false }], LAPTOP);
    const r = rectOf(odd, 'x');
    expect(r.width).toBeGreaterThanOrEqual(minWidth);
    expect(r.height).toBeGreaterThanOrEqual(minHeight);
  });

  it('stays tidy for every mix of windows and screen sizes', () => {
    const pool = [reader('about'), reader('papers', 700, 620), utility('contact'), reader('post', 880, 700), utility('flock', 400, 600), reader('terminal', 640, 420)];
    for (const width of [700, 900, 1100, 1300, 1600, 2400]) {
      for (const height of [420, 600, 780, 1100]) {
        for (let count = 1; count <= pool.length; count++) {
          const area: Rect = { left: 124, top: 14, width, height };
          const result = tileLayout(pool.slice(0, count), area);
          expectTidy(result, area);
          expect(result.rects.size + result.overflow.length).toBe(count);
          for (const r of result.rects.values()) {
            expect(r.width).toBeGreaterThanOrEqual(Math.min(minWidth, width));
            expect(r.height).toBeGreaterThanOrEqual(Math.min(minHeight, height));
          }
        }
      }
    }
  });
});
