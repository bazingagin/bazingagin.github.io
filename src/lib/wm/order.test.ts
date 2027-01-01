import { describe, expect, it } from 'vitest';
import { keptInView, swapped, withOpened, without } from './order';

const readers = new Set(['about', 'papers', 'post', 'terminal']);
const isReader = (id: string) => readers.has(id);

describe('withOpened', () => {
  it('makes a reading window the main one', () => {
    expect(withOpened(['about'], 'papers', isReader)).toEqual(['papers', 'about']);
  });

  it('slots a utility in beside the main window instead', () => {
    expect(withOpened(['papers', 'about'], 'contact', isReader)).toEqual(['papers', 'contact', 'about']);
  });

  it('lets a utility be main when nothing else is open, or only utilities are', () => {
    expect(withOpened([], 'contact', isReader)).toEqual(['contact']);
    expect(withOpened(['contact'], 'flock', isReader)).toEqual(['flock', 'contact']);
  });

  it('moves a window that is already open instead of listing it twice', () => {
    expect(withOpened(['papers', 'contact', 'about'], 'about', isReader)).toEqual(['about', 'papers', 'contact']);
    expect(withOpened(['papers', 'about', 'contact'], 'contact', isReader)).toEqual(['papers', 'contact', 'about']);
  });

  it('does not change the list it was given', () => {
    const before = ['about'] as const;
    withOpened(before, 'papers', isReader);
    expect(before).toEqual(['about']);
  });
});

describe('without', () => {
  it('removes a window', () => {
    expect(without(['papers', 'about', 'contact'], 'about', isReader)).toEqual(['papers', 'contact']);
  });

  it('hands the main spot to the next reading window, not to a utility', () => {
    expect(without(['papers', 'contact', 'about'], 'papers', isReader)).toEqual(['about', 'contact']);
  });

  it('leaves utilities in order when no reading window is left', () => {
    expect(without(['papers', 'contact', 'flock'], 'papers', isReader)).toEqual(['contact', 'flock']);
  });

  it('ignores a window that is not open', () => {
    expect(without(['papers'], 'ghost', isReader)).toEqual(['papers']);
  });

  it('leaves an arrangement the visitor made alone when a side window goes', () => {
    // A utility dragged into the main spot stays there when something else is closed.
    expect(without(['blog', 'about', 'contact'], 'contact', isReader)).toEqual(['blog', 'about']);
  });
});

describe('swapped', () => {
  it('trades the places of two windows', () => {
    expect(swapped(['papers', 'about', 'contact'], 'papers', 'contact')).toEqual(['contact', 'about', 'papers']);
  });

  it('does nothing when either window is missing or they are the same', () => {
    expect(swapped(['papers', 'about'], 'papers', 'ghost')).toEqual(['papers', 'about']);
    expect(swapped(['papers', 'about'], 'about', 'about')).toEqual(['papers', 'about']);
  });
});

describe('keptInView', () => {
  it('leaves the order alone when the window already has a visible slot', () => {
    expect(keptInView(['papers', 'about', 'contact', 'blog'], 'about', 3)).toEqual(['papers', 'about', 'contact', 'blog']);
  });

  it('moves a window that would not fit into the last visible slot', () => {
    expect(keptInView(['papers', 'about', 'contact', 'blog'], 'blog', 3)).toEqual(['papers', 'about', 'blog', 'contact']);
  });

  it('makes it the main window when only one fits', () => {
    expect(keptInView(['papers', 'about', 'contact'], 'contact', 1)).toEqual(['contact', 'papers', 'about']);
    expect(keptInView(['papers', 'about', 'contact'], 'contact', 0)).toEqual(['contact', 'papers', 'about']);
  });

  it('ignores a window that is not open', () => {
    expect(keptInView(['papers'], 'ghost', 1)).toEqual(['papers']);
  });
});
