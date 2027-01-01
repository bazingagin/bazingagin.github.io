import { describe, expect, it } from 'vitest';
import { bottom, containsPoint, overlapArea, right, type Rect } from './geometry';
import { placeFloating } from './place';

const AREA: Rect = { left: 124, top: 14, width: 1300, height: 780 };
const inside = (r: Rect, area: Rect) => r.left >= area.left && r.top >= area.top && right(r) <= right(area) && bottom(r) <= bottom(area);

describe('geometry', () => {
  it('measures how much two rectangles overlap', () => {
    const a: Rect = { left: 0, top: 0, width: 100, height: 100 };
    expect(overlapArea(a, { left: 50, top: 50, width: 100, height: 100 })).toBe(2500);
    expect(overlapArea(a, { left: 100, top: 0, width: 50, height: 50 })).toBe(0);
    expect(overlapArea(a, { left: 300, top: 300, width: 10, height: 10 })).toBe(0);
  });

  it('knows whether a point is inside a rectangle', () => {
    const r: Rect = { left: 10, top: 20, width: 30, height: 40 };
    expect(containsPoint(r, 10, 20)).toBe(true);
    expect(containsPoint(r, 39, 59)).toBe(true);
    expect(containsPoint(r, 40, 30)).toBe(false);
    expect(containsPoint(r, 20, 61)).toBe(false);
  });
});

describe('placeFloating', () => {
  it('starts at the top-left of the free area', () => {
    expect(placeFloating([], { width: 620, height: 600 }, AREA)).toEqual({ left: AREA.left, top: AREA.top, width: 620, height: 600 });
  });

  it('puts a second window beside the first when there is room, not on top of it', () => {
    const first: Rect = { left: AREA.left, top: AREA.top, width: 620, height: 600 };
    const second = placeFloating([first], { width: 640, height: 420 }, AREA);
    expect(overlapArea(first, second)).toBe(0);
    expect(inside(second, AREA)).toBe(true);
  });

  it('covers as little as possible when the desk is full', () => {
    const first: Rect = { left: AREA.left, top: AREA.top, width: 620, height: 600 };
    const second = placeFloating([first], { width: 880, height: 700 }, AREA);
    expect(inside(second, AREA)).toBe(true);
    const onTop = overlapArea(first, { ...second, left: first.left, top: first.top });
    expect(overlapArea(first, second)).toBeLessThan(onTop);
  });

  it('never hides the title bar of a window underneath completely', () => {
    const first: Rect = { left: AREA.left, top: AREA.top, width: 1300, height: 780 };
    const second = placeFloating([first], { width: 1300, height: 780 }, AREA);
    expect(second.left !== first.left || second.top !== first.top).toBe(true);
  });

  it('shrinks a window that is bigger than the area to fit it', () => {
    const small: Rect = { left: 0, top: 0, width: 500, height: 300 };
    const placed = placeFloating([], { width: 880, height: 700 }, small);
    expect(placed).toEqual(small);
  });

  it('copes with sizes that make no sense', () => {
    const placed = placeFloating([], { width: Number.NaN, height: -1 }, AREA);
    expect(inside(placed, AREA)).toBe(true);
    expect(placed.width).toBeGreaterThan(0);
    expect(placed.height).toBeGreaterThan(0);
  });
});
