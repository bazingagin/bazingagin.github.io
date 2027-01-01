import { describe, expect, it } from 'vitest';
import {
  DEFAULT_LEVEL,
  LEVEL,
  LEVELS,
  MAX_LEVEL,
  MIN_LEVEL,
  POST_KEEPS,
  clampLevel,
  describeLevel,
  isLevel,
  isShownAt,
  levelAfterHashChange,
  levelHash,
  levelLookup,
  levelsFrom,
  parseLevelHash,
  pathBetween,
} from './levels';

describe('LEVELS', () => {
  it('runs from one line to lossless with unique, URL-safe ids', () => {
    expect(LEVELS[MIN_LEVEL].id).toBe('line');
    expect(LEVELS[MAX_LEVEL].id).toBe('lossless');
    expect(new Set(LEVELS.map((l) => l.id)).size).toBe(LEVELS.length);
    for (const level of LEVELS) expect(level.id).toMatch(/^[a-z]+$/);
  });

  it('agrees with the LEVEL lookup used by the templates', () => {
    expect(Object.keys(LEVEL)).toEqual(LEVELS.map((l) => l.id));
    expect(Object.values(LEVEL)).toEqual(LEVELS.map((_, index) => index));
  });

  it('has a default inside the range', () => {
    expect(isLevel(DEFAULT_LEVEL)).toBe(true);
  });
});

describe('isLevel', () => {
  it('accepts whole numbers in range only', () => {
    expect(isLevel(MIN_LEVEL)).toBe(true);
    expect(isLevel(MAX_LEVEL)).toBe(true);
    expect(isLevel(MAX_LEVEL + 1)).toBe(false);
    expect(isLevel(-1)).toBe(false);
    expect(isLevel(1.5)).toBe(false);
    expect(isLevel(Number.NaN)).toBe(false);
  });
});

describe('clampLevel', () => {
  it('rounds and clamps into the range', () => {
    expect(clampLevel(-3)).toBe(MIN_LEVEL);
    expect(clampLevel(99)).toBe(MAX_LEVEL);
    expect(clampLevel(2.6)).toBe(3);
  });

  it('falls back to the default for values that are not numbers', () => {
    expect(clampLevel(Number.NaN)).toBe(DEFAULT_LEVEL);
    expect(clampLevel(Number.POSITIVE_INFINITY)).toBe(DEFAULT_LEVEL);
  });
});

describe('parseLevelHash', () => {
  it('reads a level id, with or without the #', () => {
    expect(parseLevelHash('#line')).toBe(0);
    expect(parseLevelHash('#lossless')).toBe(MAX_LEVEL);
    expect(parseLevelHash('summary')).toBe(2);
  });

  it('ignores case', () => {
    expect(parseLevelHash('#TLDR')).toBe(1);
  });

  it('reads a level number', () => {
    expect(parseLevelHash('#0')).toBe(0);
    expect(parseLevelHash(`#${MAX_LEVEL}`)).toBe(MAX_LEVEL);
  });

  it('returns null for anything else', () => {
    expect(parseLevelHash('')).toBeNull();
    expect(parseLevelHash('#')).toBeNull();
    expect(parseLevelHash('#contact')).toBeNull();
    expect(parseLevelHash('#paper-jiang2022few')).toBeNull();
    expect(parseLevelHash(`#${MAX_LEVEL + 1}`)).toBeNull();
    expect(parseLevelHash('#-1')).toBeNull();
    expect(parseLevelHash('#2.5')).toBeNull();
    expect(parseLevelHash('#22')).toBeNull();
  });
});

describe('levelLookup', () => {
  it('lists every hash value that names a level, agreeing with parseLevelHash', () => {
    const table = levelLookup();
    expect(Object.keys(table)).toHaveLength(LEVELS.length * 2);
    for (const [value, level] of Object.entries(table)) expect(parseLevelHash(`#${value}`)).toBe(level);
  });

  it('does not answer for names that every object has', () => {
    expect(parseLevelHash('#constructor')).toBeNull();
    expect(parseLevelHash('#toString')).toBeNull();
  });
});

describe('levelAfterHashChange', () => {
  it('follows a hash that names a level', () => {
    expect(levelAfterHashChange('#lossless', 1)).toBe(MAX_LEVEL);
    expect(levelAfterHashChange('#0', 3)).toBe(0);
  });

  it('goes back to the resting level when the hash is removed (Back to the bare URL)', () => {
    expect(levelAfterHashChange('', 4)).toBe(DEFAULT_LEVEL);
    expect(levelAfterHashChange('#', 0)).toBe(DEFAULT_LEVEL);
  });

  it('stays put for a link to a place on the page', () => {
    expect(levelAfterHashChange('#paper-jiang2022few', 3)).toBe(3);
    expect(levelAfterHashChange('#contact', 1)).toBe(1);
  });
});

describe('levelHash', () => {
  it('round-trips through parseLevelHash', () => {
    for (let level = MIN_LEVEL; level <= MAX_LEVEL; level += 1) {
      expect(parseLevelHash(levelHash(level))).toBe(level);
    }
  });

  it('rejects a level outside the range', () => {
    expect(() => levelHash(MAX_LEVEL + 1)).toThrow(RangeError);
  });
});

describe('levelsFrom', () => {
  it('lists the levels a block is shown at', () => {
    expect(levelsFrom(2)).toBe('2 3 4');
    expect(levelsFrom(1, 2)).toBe('1 2');
    expect(levelsFrom(MAX_LEVEL)).toBe(String(MAX_LEVEL));
  });

  it('rejects ranges that make no sense', () => {
    expect(() => levelsFrom(3, 2)).toThrow(RangeError);
    expect(() => levelsFrom(-1)).toThrow(RangeError);
    expect(() => levelsFrom(0, MAX_LEVEL + 1)).toThrow(RangeError);
  });
});

describe('isShownAt', () => {
  it('checks the list written by levelsFrom', () => {
    expect(isShownAt(levelsFrom(2), 1)).toBe(false);
    expect(isShownAt(levelsFrom(2), 2)).toBe(true);
    expect(isShownAt(levelsFrom(1, 2), 3)).toBe(false);
  });

  it('treats a block without a list as always shown', () => {
    expect(isShownAt(null, 0)).toBe(true);
    expect(isShownAt(undefined, 4)).toBe(true);
  });

  it('does not confuse 1 with 11', () => {
    expect(isShownAt('11', 1)).toBe(false);
  });
});

describe('pathBetween', () => {
  it('lists every step after the start, in either direction', () => {
    expect(pathBetween(0, 2)).toEqual([1, 2]);
    expect(pathBetween(4, 1)).toEqual([3, 2, 1]);
    expect(pathBetween(2, 2)).toEqual([]);
  });
});

describe('describeLevel', () => {
  it('names the level and its place on the dial', () => {
    expect(describeLevel(2)).toBe(`summary, level 2 of ${MAX_LEVEL}`);
  });
});

describe('POST_KEEPS', () => {
  it('describes every level of the dial for a blog post', () => {
    expect(POST_KEEPS).toHaveLength(LEVELS.length);
    POST_KEEPS.forEach((text) => expect(text.trim()).not.toBe(''));
  });
});
