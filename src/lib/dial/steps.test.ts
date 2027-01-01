import { describe, expect, it } from 'vitest';
import { isPlainClick, nextStep, opensAt, stepHint } from './steps';

describe('opensAt', () => {
  it('is the first level of a block shown from some level up', () => {
    expect(opensAt('2 3 4')).toEqual([2]);
    expect(opensAt('0 1 2 3 4')).toEqual([0]);
  });

  it('is the one level of a block shown at a single level', () => {
    expect(opensAt('1')).toEqual([1]);
  });

  it('counts each run of a block that comes and goes', () => {
    expect(opensAt('1 3 4')).toEqual([1, 3]);
  });

  it('does not depend on the order of the list', () => {
    expect(opensAt('4 2 3')).toEqual([2]);
  });

  it('ignores anything that is not a dial level', () => {
    expect(opensAt('')).toEqual([]);
    expect(opensAt('x 9 -1 2.5')).toEqual([]);
    expect(opensAt('  3   4 ')).toEqual([3]);
  });
});

describe('nextStep', () => {
  // A paper in the list: shown from summary, details at full text, abstract at lossless.
  const paper = ['2 3 4', '3 4', '4'];

  it('is the nearest looser level at which something in the row opens', () => {
    expect(nextStep(paper, 1)).toBe(2);
    expect(nextStep(paper, 2)).toBe(3);
    expect(nextStep(paper, 3)).toBe(4);
  });

  it('is null when the row is fully open', () => {
    expect(nextStep(paper, 4)).toBeNull();
    expect(nextStep(['2 3 4', '3 4'], 3)).toBeNull();
  });

  it('skips levels at which the row shows nothing new', () => {
    // Contact: a row of links at tl;dr and summary, the full list from full text.
    expect(nextStep(['1 2', '3 4'], 1)).toBe(3);
    expect(nextStep(['1 2', '3 4'], 2)).toBe(3);
  });

  it('counts a longer version that replaces a shorter one', () => {
    // The bio: one sentence, then a paragraph, then all of it.
    const bio = ['1', '2', '3 4'];
    expect(nextStep(bio, 0)).toBe(1);
    expect(nextStep(bio, 1)).toBe(2);
    expect(nextStep(bio, 2)).toBe(3);
    expect(nextStep(bio, 3)).toBeNull();
  });

  it('never goes back to a tighter level', () => {
    expect(nextStep(['1 2'], 2)).toBeNull();
    expect(nextStep(['0 1 2 3 4'], 0)).toBeNull();
  });

  it('is null for a row without gates', () => {
    expect(nextStep([], 0)).toBeNull();
  });
});

describe('stepHint', () => {
  it('names the level a click leads to', () => {
    expect(stepHint(2)).toBe('more at “summary”');
    expect(stepHint(3)).toBe('more at “full text”');
    expect(stepHint(4)).toBe('more at “lossless”');
  });

  it('refuses a level that does not exist', () => {
    expect(() => stepHint(5)).toThrow(RangeError);
    expect(() => stepHint(1.5)).toThrow(RangeError);
  });
});

describe('isPlainClick', () => {
  const plain = { button: 0, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false };

  it('accepts a primary click without modifier keys', () => {
    expect(isPlainClick(plain)).toBe(true);
  });

  it('leaves other buttons to the browser', () => {
    expect(isPlainClick({ ...plain, button: 1 })).toBe(false);
  });

  it('leaves modified clicks to the browser (open in a new tab, download…)', () => {
    expect(isPlainClick({ ...plain, metaKey: true })).toBe(false);
    expect(isPlainClick({ ...plain, ctrlKey: true })).toBe(false);
    expect(isPlainClick({ ...plain, shiftKey: true })).toBe(false);
    expect(isPlainClick({ ...plain, altKey: true })).toBe(false);
  });
});
