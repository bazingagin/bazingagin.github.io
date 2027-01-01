import { describe, expect, it } from 'vitest';
import { DEFAULT_LAYOUT, LAYOUT_MODES, nextLayout, parseLayout, showsOneWindow } from './mode';

describe('parseLayout', () => {
  it('accepts every known layout', () => {
    for (const mode of LAYOUT_MODES) expect(parseLayout(mode)).toBe(mode);
  });

  it('falls back to the default for anything else', () => {
    for (const value of [null, undefined, '', 'TILE', 'grid', 3, {}, ['tile']]) expect(parseLayout(value)).toBe(DEFAULT_LAYOUT);
  });

  it('opens one window at a time by default', () => {
    expect(DEFAULT_LAYOUT).toBe('single');
  });
});

describe('nextLayout', () => {
  it('goes round every layout and comes back to the start', () => {
    const seen = LAYOUT_MODES.reduce<string[]>((path) => [...path, nextLayout(parseLayout(path[path.length - 1]))], [DEFAULT_LAYOUT]);
    expect(seen.slice(0, -1).sort()).toEqual([...LAYOUT_MODES].sort());
    expect(seen[seen.length - 1]).toBe(DEFAULT_LAYOUT);
  });

  it('never stays where it is', () => {
    for (const mode of LAYOUT_MODES) expect(nextLayout(mode)).not.toBe(mode);
  });
});

describe('showsOneWindow', () => {
  it('is true only for the single layout', () => {
    expect(LAYOUT_MODES.filter(showsOneWindow)).toEqual(['single']);
  });
});
