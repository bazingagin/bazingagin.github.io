import { describe, expect, it } from 'vitest';
import { coveredLength, findRepeats, repeatAt, replay, sizeClass } from './lz77';

const BIO =
  'good representations remove accidental complexity while preserving the structure needed to reason, generalize, and create. ' +
  'constrained representations can improve generalization and interpretability.';

describe('findRepeats', () => {
  it('finds nothing in text without repeats', () => {
    expect(findRepeats('abcdefgh')).toEqual([]);
    expect(findRepeats('')).toEqual([]);
  });

  it('finds a simple back-reference', () => {
    expect(findRepeats('gzip and gzip')).toEqual([{ start: 9, length: 4, distance: 9 }]);
  });

  it('lets a repeat overlap its own source, as LZ77 does', () => {
    expect(findRepeats('abcabcabc')).toEqual([{ start: 3, length: 6, distance: 3 }]);
  });

  it('takes the longest earlier match', () => {
    expect(findRepeats('abcde-abc+abcde').at(-1)).toEqual({ start: 10, length: 5, distance: 10 });
  });

  it('takes the nearest of equally long matches', () => {
    expect(findRepeats('xyz1xyz2xyz').at(-1)).toEqual({ start: 8, length: 3, distance: 4 });
  });

  it('ignores repeats shorter than the minimum', () => {
    expect(findRepeats('ab-ab-ab', { minLength: 6 })).toEqual([]);
    expect(findRepeats('ab_ab', { minLength: 2 })).toEqual([{ start: 3, length: 2, distance: 3 }]);
  });

  it('caps the length of one repeat', () => {
    const repeats = findRepeats('a'.repeat(1000));
    expect(Math.max(...repeats.map((r) => r.length))).toBe(258);
    expect(replay('a'.repeat(1000), repeats)).toBe('a'.repeat(1000));
  });

  it('cannot see further back than the window', () => {
    const filler = Array.from({ length: 40 }, (_, i) => String.fromCharCode(0x4e00 + i)).join('');
    const text = `PHRASE${filler}PHRASE`;
    expect(findRepeats(text, { window: 16 })).toEqual([]);
    expect(findRepeats(text, { window: 64 })).toEqual([{ start: 46, length: 6, distance: 46 }]);
  });

  it('returns repeats in order, never overlapping each other', () => {
    const repeats = findRepeats(BIO.repeat(3));
    for (let i = 1; i < repeats.length; i += 1) {
      expect(repeats[i].start).toBeGreaterThanOrEqual(repeats[i - 1].start + repeats[i - 1].length);
    }
  });

  it('only tries the newest few candidates when the chain is capped', () => {
    // The long match is the oldest of three candidates for "abc".
    const text = 'abcdef-abcx+abcy=abcdef';
    expect(findRepeats(text).at(-1)).toEqual({ start: 17, length: 6, distance: 17 });
    expect(findRepeats(text, { maxChain: 1 })).toContainEqual({ start: 17, length: 3, distance: 5 });
  });

  it('rejects options that make no sense', () => {
    expect(() => findRepeats('abc', { minLength: 0 })).toThrow(RangeError);
    expect(() => findRepeats('abc', { minLength: 4, maxLength: 3 })).toThrow(RangeError);
    expect(() => findRepeats('abc', { window: 0 })).toThrow(RangeError);
    expect(() => findRepeats('abc', { maxChain: 0 })).toThrow(RangeError);
  });
});

describe('replay', () => {
  it('rebuilds the text from literals and back-references alone', () => {
    for (const text of [BIO, BIO.repeat(4), 'I’m — “quoted” ★ naïve', 'aaaaaaaaaaaaaaaa', 'abcabcabcabcx']) {
      expect(replay(text, findRepeats(text))).toBe(text);
    }
  });

  it('rejects a reference that points before the start of the text', () => {
    expect(() => replay('abcabc', [{ start: 3, length: 3, distance: 9 }])).toThrow(RangeError);
  });

  it('rejects a reference that points nowhere back', () => {
    expect(() => replay('abcabc', [{ start: 3, length: 3, distance: 0 }])).toThrow(RangeError);
  });

  it('rejects repeats that overlap or run past the end', () => {
    expect(() => replay('abcabc', [{ start: 3, length: 9, distance: 3 }])).toThrow(RangeError);
    const overlapping = [
      { start: 3, length: 3, distance: 3 },
      { start: 4, length: 2, distance: 3 },
    ];
    expect(() => replay('abcabcabc', overlapping)).toThrow(RangeError);
  });
});

describe('coveredLength', () => {
  it('adds up the characters stored as references', () => {
    expect(coveredLength(findRepeats('abcabcabc'))).toBe(6);
    expect(coveredLength([])).toBe(0);
  });
});

describe('repeatAt', () => {
  // Four separate repeats with literals before, between and after them.
  const repeats = [
    { start: 4, length: 3, distance: 4 },
    { start: 9, length: 5, distance: 9 },
    { start: 14, length: 2, distance: 3 },
    { start: 30, length: 10, distance: 20 },
  ];

  it('finds the repeat covering a position, wherever it is in the list', () => {
    for (const repeat of repeats) {
      expect(repeatAt(repeats, repeat.start)).toBe(repeat);
      expect(repeatAt(repeats, repeat.start + repeat.length - 1)).toBe(repeat);
    }
  });

  it('returns null on a literal: before, between and after the repeats', () => {
    for (const literal of [0, 3, 7, 8, 16, 29, 40, 99]) expect(repeatAt(repeats, literal)).toBeNull();
    expect(repeatAt([], 3)).toBeNull();
  });

  it('agrees with a straightforward search on real text', () => {
    const text = 'gzip and gzip and kNN; gzip, kNN and gzip again.';
    const found = findRepeats(text);
    expect(found.length).toBeGreaterThan(2);
    for (let index = 0; index < text.length; index += 1) {
      const expected = found.find((r) => index >= r.start && index < r.start + r.length) ?? null;
      expect(repeatAt(found, index)).toBe(expected);
    }
  });
});

describe('sizeClass', () => {
  it('sorts repeats into short, medium and long', () => {
    expect(sizeClass(3)).toBe('short');
    expect(sizeClass(7)).toBe('short');
    expect(sizeClass(8)).toBe('medium');
    expect(sizeClass(19)).toBe('medium');
    expect(sizeClass(20)).toBe('long');
  });
});
