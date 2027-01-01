import { describe, expect, it } from 'vitest';
import { makeGrain, MAX_TILE_SIZE, parseColor, type Rgb } from './grain';

const INK: Rgb = { r: 27, g: 27, b: 25 };
const ACCENT: Rgb = { r: 250, g: 100, b: 0 };

function pixels(data: Uint8ClampedArray): Array<readonly [number, number, number, number]> {
  return Array.from({ length: data.length / 4 }, (_, i) => [data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]] as const);
}

describe('parseColor', () => {
  it('reads the hex forms used by the design tokens', () => {
    expect(parseColor('#1b1b19')).toEqual({ r: 27, g: 27, b: 25 });
    expect(parseColor('  #FA6400 ')).toEqual({ r: 250, g: 100, b: 0 });
    expect(parseColor('#fff')).toEqual({ r: 255, g: 255, b: 255 });
  });

  it('reads rgb() as returned by computed styles', () => {
    expect(parseColor('rgb(30, 55, 153)')).toEqual({ r: 30, g: 55, b: 153 });
    expect(parseColor('rgb(30 55 153)')).toEqual({ r: 30, g: 55, b: 153 });
    expect(parseColor('rgba(30, 55, 153, 0.5)')).toEqual({ r: 30, g: 55, b: 153 });
  });

  it('returns null for anything else', () => {
    expect(parseColor('')).toBeNull();
    expect(parseColor('tomato')).toBeNull();
    expect(parseColor('#12')).toBeNull();
    expect(parseColor('#gggggg')).toBeNull();
    expect(parseColor('rgb(300, 0, 0)')).toBeNull();
    expect(parseColor('var(--ink)')).toBeNull();
  });
});

describe('makeGrain', () => {
  const base = { size: 32, seed: 5, ink: INK, accent: ACCENT };

  it('fills a square RGBA tile', () => {
    expect(makeGrain(base)).toHaveLength(32 * 32 * 4);
  });

  it('is reproducible for a seed and differs between seeds', () => {
    expect(makeGrain(base)).toEqual(makeGrain(base));
    expect(makeGrain({ ...base, seed: 6 })).not.toEqual(makeGrain(base));
  });

  it('paints only in ink and the accent colour', () => {
    pixels(makeGrain(base)).forEach(([r, g, b]) => {
      const isInk = r === INK.r && g === INK.g && b === INK.b;
      const isAccent = r === ACCENT.r && g === ACCENT.g && b === ACCENT.b;
      expect(isInk || isAccent).toBe(true);
    });
  });

  it('uses the accent for roughly the requested share', () => {
    const all = pixels(makeGrain({ ...base, size: 64, accentShare: 0.25 }));
    const accent = all.filter(([r]) => r === ACCENT.r).length / all.length;
    expect(accent).toBeGreaterThan(0.18);
    expect(accent).toBeLessThan(0.32);
  });

  it('varies in strength like Gaussian noise, without being flat', () => {
    const alphas = pixels(makeGrain({ ...base, size: 64 })).map(([, , , a]) => a);
    const mean = alphas.reduce((sum, a) => sum + a, 0) / alphas.length;
    expect(mean).toBeGreaterThan(60);
    expect(mean).toBeLessThan(200);
    expect(new Set(alphas).size).toBeGreaterThan(40);
  });

  it('rejects sizes it cannot draw', () => {
    expect(() => makeGrain({ ...base, size: 0 })).toThrow(RangeError);
    expect(() => makeGrain({ ...base, size: 12.5 })).toThrow(RangeError);
    expect(() => makeGrain({ ...base, size: MAX_TILE_SIZE + 1 })).toThrow(RangeError);
  });

  it('rejects an accent share outside 0..1', () => {
    expect(() => makeGrain({ ...base, accentShare: 1.5 })).toThrow(RangeError);
  });
});
