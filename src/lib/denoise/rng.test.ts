import { describe, expect, it } from 'vitest';
import { formatSeed, gaussian, nextSeed, seededRng, shuffled } from './rng';

describe('seededRng', () => {
  it('repeats exactly for the same seed', () => {
    const a = seededRng(42);
    const b = seededRng(42);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
  });

  it('differs between seeds and stays inside [0, 1)', () => {
    const a = seededRng(1);
    const b = seededRng(2);
    const first = Array.from({ length: 50 }, () => a());
    const second = Array.from({ length: 50 }, () => b());
    expect(first).not.toEqual(second);
    [...first, ...second].forEach((value) => {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(1);
    });
  });
});

describe('gaussian', () => {
  it('has mean near 0 and variance near 1', () => {
    const rng = seededRng(7);
    const samples = Array.from({ length: 4000 }, () => gaussian(rng));
    const mean = samples.reduce((sum, x) => sum + x, 0) / samples.length;
    const variance = samples.reduce((sum, x) => sum + (x - mean) ** 2, 0) / samples.length;
    expect(Math.abs(mean)).toBeLessThan(0.08);
    expect(variance).toBeGreaterThan(0.85);
    expect(variance).toBeLessThan(1.15);
  });

  it('never returns a value that is not finite', () => {
    const zeroThenHalf = [0, 0.5];
    let i = 0;
    const rng = () => zeroThenHalf[i++ % zeroThenHalf.length];
    expect(Number.isFinite(gaussian(rng))).toBe(true);
  });
});

describe('shuffled', () => {
  it('returns a new array with the same items', () => {
    const items = ['a', 'b', 'c', 'd', 'e'] as const;
    const result = shuffled(items, seededRng(3));
    expect(result).not.toBe(items);
    expect([...result].sort()).toEqual([...items].sort());
    expect(items).toEqual(['a', 'b', 'c', 'd', 'e']);
  });

  it('is reproducible for a seed', () => {
    const items = [1, 2, 3, 4, 5, 6];
    expect(shuffled(items, seededRng(9))).toEqual(shuffled(items, seededRng(9)));
  });

  it('handles empty and single-item lists', () => {
    expect(shuffled([], seededRng(1))).toEqual([]);
    expect(shuffled(['x'], seededRng(1))).toEqual(['x']);
  });
});

describe('seeds', () => {
  it('nextSeed gives a different unsigned 32-bit seed, deterministically', () => {
    const next = nextSeed(1234);
    expect(next).not.toBe(1234);
    expect(next).toBe(nextSeed(1234));
    expect(Number.isInteger(next)).toBe(true);
    expect(next).toBeGreaterThanOrEqual(0);
    expect(next).toBeLessThanOrEqual(0xffffffff);
  });

  it('formatSeed shows four hex digits', () => {
    expect(formatSeed(0)).toBe('0000');
    expect(formatSeed(0x3fa2)).toBe('3fa2');
    expect(formatSeed(0xabcd1234)).toBe('1234');
  });
});
