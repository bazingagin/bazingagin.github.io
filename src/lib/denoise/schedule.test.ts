import { describe, expect, it } from 'vitest';
import { alphaBar, clampT, formatT, parsePinnedT, T_MAX, toUnit, visualsAt } from './schedule';

describe('clampT', () => {
  it('keeps whole timesteps inside the range', () => {
    expect(clampT(0)).toBe(0);
    expect(clampT(347)).toBe(347);
    expect(clampT(T_MAX)).toBe(T_MAX);
  });

  it('rounds and clamps anything else', () => {
    expect(clampT(346.6)).toBe(347);
    expect(clampT(-20)).toBe(0);
    expect(clampT(5000)).toBe(T_MAX);
  });

  it('treats values that are not numbers as a finished page', () => {
    expect(clampT(Number.NaN)).toBe(0);
    expect(clampT(Number.POSITIVE_INFINITY)).toBe(0);
  });
});

describe('toUnit', () => {
  it('maps a timestep onto 0..1', () => {
    expect(toUnit(0)).toBe(0);
    expect(toUnit(500)).toBe(0.5);
    expect(toUnit(T_MAX)).toBe(1);
    expect(toUnit(99999)).toBe(1);
  });
});

describe('formatT', () => {
  it('pads to four digits so the readout never changes width', () => {
    expect(formatT(0)).toBe('0000');
    expect(formatT(47)).toBe('0047');
    expect(formatT(1000)).toBe('1000');
  });

  it('formats out-of-range input as the nearest valid timestep', () => {
    expect(formatT(-3)).toBe('0000');
    expect(formatT(12.4)).toBe('0012');
  });
});

describe('parsePinnedT', () => {
  it('reads ?t= from a query string', () => {
    expect(parsePinnedT('?t=500')).toBe(500);
    expect(parsePinnedT('?foo=1&t=0')).toBe(0);
    expect(parsePinnedT('t=1000')).toBe(1000);
  });

  it('returns null when there is no usable value', () => {
    expect(parsePinnedT('')).toBeNull();
    expect(parsePinnedT('?t=')).toBeNull();
    expect(parsePinnedT('?t=abc')).toBeNull();
    expect(parsePinnedT('?t=12abc')).toBeNull();
    expect(parsePinnedT('?t=-5')).toBeNull();
    expect(parsePinnedT('?t=1001')).toBeNull();
    expect(parsePinnedT('?t=3.5')).toBeNull();
  });
});

describe('alphaBar (cosine schedule)', () => {
  it('is all signal at t=0 and all noise at t=T', () => {
    expect(alphaBar(0)).toBeCloseTo(1, 6);
    expect(alphaBar(1)).toBeCloseTo(0, 6);
  });

  it('falls monotonically', () => {
    const samples = Array.from({ length: 21 }, (_, i) => alphaBar(i / 20));
    samples.slice(1).forEach((value, i) => expect(value).toBeLessThan(samples[i]));
  });

  it('is about half way at the middle', () => {
    expect(alphaBar(0.5)).toBeGreaterThan(0.45);
    expect(alphaBar(0.5)).toBeLessThan(0.55);
  });

  it('clamps input outside 0..1', () => {
    expect(alphaBar(-1)).toBeCloseTo(1, 6);
    expect(alphaBar(2)).toBeCloseTo(0, 6);
  });
});

describe('visualsAt', () => {
  it('is perfectly clean at t=0', () => {
    expect(visualsAt(0)).toEqual({ veil: 0, grain: 0, blur: 0 });
  });

  it('is fully covered at t=T', () => {
    const full = visualsAt(1);
    expect(full.veil).toBeCloseTo(1, 3);
    expect(full.grain).toBeCloseTo(1, 3);
    expect(full.blur).toBeGreaterThan(3);
  });

  it('mixes signal and noise like x_t: veil = 1 - sqrt(alphaBar), grain = sqrt(1 - alphaBar)', () => {
    const mid = visualsAt(0.5);
    const a = alphaBar(0.5);
    expect(mid.veil).toBeCloseTo(1 - Math.sqrt(a), 3);
    expect(mid.grain).toBeCloseTo(Math.sqrt(1 - a), 3);
  });

  it('sharpens well before the end so text is readable early', () => {
    expect(visualsAt(0.25).blur).toBeLessThan(0.75);
    expect(visualsAt(0.25).blur).toBeLessThan(visualsAt(0.5).blur);
  });

  it('rounds to three decimals so unchanged frames can be skipped', () => {
    const { veil, grain, blur } = visualsAt(0.3333);
    [veil, grain, blur].forEach((value) => expect(Number(value.toFixed(3))).toBe(value));
  });
});
