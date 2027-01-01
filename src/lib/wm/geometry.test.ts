import { describe, expect, it } from 'vitest';
import { unscaled } from './geometry';

describe('unscaled', () => {
  it('leaves a distance alone when nothing is scaled', () => {
    expect(unscaled(120, 600, 600)).toBe(120);
  });

  it('turns a distance measured on a shrunken box back into layout pixels', () => {
    // A window drawn at a twentieth of its height while it grows out of the dock.
    expect(unscaled(107.05, 30, 600)).toBeCloseTo(2141, 5);
  });

  it('works for a box drawn larger than it is laid out', () => {
    expect(unscaled(300, 1200, 600)).toBe(150);
  });

  it('keeps the sign of the distance', () => {
    expect(unscaled(-10, 300, 600)).toBe(-20);
  });

  it('falls back to the measured distance when the box has no usable size', () => {
    for (const [rendered, layout] of [[0, 600], [600, 0], [NaN, 600], [600, NaN], [-5, 600], [Infinity, 600]]) {
      expect(unscaled(42, rendered, layout)).toBe(42);
    }
  });
});
