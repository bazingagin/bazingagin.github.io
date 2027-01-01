import { describe, expect, it } from 'vitest';
import { returnTarget, withOpener, withoutWindow, type Openers } from './trail';

const none: Openers = new Map();
const all = () => true;

describe('withOpener', () => {
  it('remembers which window another was opened from', () => {
    expect([...withOpener(none, 'post', 'blog')]).toEqual([['post', 'blog']]);
  });

  it('forgets where a window came from once it is opened from the desktop', () => {
    const known = withOpener(none, 'post', 'blog');
    expect(withOpener(known, 'post', null).size).toBe(0);
    expect(known.size).toBe(1);
  });

  it('changes nothing when a window with no opener is opened from the desktop', () => {
    const known = withOpener(none, 'post', 'blog');
    expect(withOpener(known, 'about', null)).toBe(known);
  });

  it('ignores a window opening itself', () => {
    expect(withOpener(none, 'papers', 'papers').size).toBe(0);
  });

  it('follows the latest opener', () => {
    const known = withOpener(withOpener(none, 'papers', 'about'), 'papers', 'terminal');
    expect(known.get('papers')).toBe('terminal');
  });

  it('keeps the trail when a window goes back to the one it came from', () => {
    const known = withOpener(none, 'post', 'blog');
    expect([...withOpener(known, 'blog', 'post')]).toEqual([['post', 'blog']]);
  });

  it('keeps the trail when a link leads back to a window further up it', () => {
    // blog -> post a -> post b, and b links back to a (or to the blog list).
    const known = withOpener(withOpener(none, 'a', 'blog'), 'b', 'a');
    expect(withOpener(known, 'a', 'b')).toBe(known);
    expect(withOpener(known, 'blog', 'b')).toBe(known);
    expect(returnTarget(withOpener(known, 'a', 'b'), 'a', all)).toBe('blog');
  });

  it('never builds a loop, whatever is opened from whatever', () => {
    const steps: [string, string][] = [['a', 'b'], ['b', 'c'], ['c', 'a'], ['a', 'c'], ['b', 'a'], ['c', 'b']];
    const known = steps.reduce<Openers>((openers, [id, opener]) => withOpener(openers, id, opener), none);
    for (const start of ['a', 'b', 'c']) {
      const walk = (id: string | undefined, left: number): number => (id === undefined || left === 0 ? left : walk(known.get(id), left - 1));
      expect(walk(start, 10)).toBeGreaterThan(0);
    }
  });

  it('returns a new map and leaves the old one alone', () => {
    const known = withOpener(none, 'post', 'blog');
    expect(known).not.toBe(none);
    expect(none.size).toBe(0);
  });
});

describe('withoutWindow', () => {
  it('forgets a closed window, both as opened and as opener', () => {
    const known = withOpener(withOpener(none, 'post', 'blog'), 'papers', 'post');
    expect(withoutWindow(known, 'post').size).toBe(0);
  });

  it('leaves the other windows alone', () => {
    const known = withOpener(withOpener(none, 'post', 'blog'), 'papers', 'about');
    expect([...withoutWindow(known, 'post')]).toEqual([['papers', 'about']]);
    expect(known.size).toBe(2);
  });
});

describe('returnTarget', () => {
  const known = withOpener(none, 'post', 'blog');

  it('goes back to the window it was opened from', () => {
    expect(returnTarget(known, 'post', all)).toBe('blog');
  });

  it('goes nowhere for a window opened from the desktop', () => {
    expect(returnTarget(known, 'blog', all)).toBeNull();
    expect(returnTarget(none, 'about', all)).toBeNull();
  });

  it('goes nowhere when the opener has been closed', () => {
    expect(returnTarget(known, 'post', (id) => id !== 'blog')).toBeNull();
  });
});
