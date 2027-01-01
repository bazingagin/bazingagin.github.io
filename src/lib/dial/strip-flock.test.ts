import { describe, expect, it } from 'vitest';
import { DEFAULT_PARAMS } from '../flock/params';
import { spread } from '../flock/stats';
import { TUNE_BIRDS, birdsForArea } from './flock-state';
import { StripFlock } from './strip-flock';

const WIDE = { width: 640, height: 120 };
const NARROW = { width: 335, height: 112 };
const SEED = 11;
const FRAME = 1 / 60;
const FRAME_MS = 1000 / 60;

/** Fly `ms` of frames on a clock that starts at `from`; returns the clock afterwards. */
function fly(flock: StripFlock, sky: { width: number; height: number }, from: number, ms: number): number {
  let now = from;
  for (; now < from + ms; now += FRAME_MS) flock.advance(FRAME, now, sky, null);
  return now;
}

function insideSky(flock: StripFlock, sky: { width: number; height: number }): boolean {
  const { x, y, count } = flock.birds;
  return Array.from({ length: count }, (_, i) => x[i] >= 0 && x[i] <= sky.width && y[i] >= 0 && y[i] <= sky.height).every(Boolean);
}

describe('StripFlock', () => {
  it('starts with as many birds as the sky has room for, already flying', () => {
    const flock = new StripFlock(WIDE, SEED);
    expect(flock.birds.count).toBe(birdsForArea(WIDE.width, WIDE.height));
    expect(flock.time).toBeGreaterThan(0);
    expect([...flock.birds.x].every(Number.isFinite)).toBe(true);
  });

  it('starts with the rules untuned', () => {
    expect(new StripFlock(WIDE, SEED).rules).toEqual(DEFAULT_PARAMS);
  });

  it('is the same flock for the same seed', () => {
    expect([...new StripFlock(WIDE, SEED).birds.x]).toEqual([...new StripFlock(WIDE, SEED).birds.x]);
  });

  it('keeps flying after every kind of change', () => {
    const flock = new StripFlock(WIDE, SEED);
    flock.setCount(200);
    fly(flock, WIDE, 0, 100);
    flock.fit(NARROW);
    fly(flock, NARROW, 100, 100);
    flock.reset();
    expect(() => fly(flock, NARROW, 200, 100)).not.toThrow();
    expect([...flock.birds.x].every(Number.isFinite)).toBe(true);
  });

  describe('fit', () => {
    it('matches the number of birds to a sky of a new size', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.fit(NARROW);
      expect(flock.birds.count).toBe(birdsForArea(NARROW.width, NARROW.height));
    });

    it('brings the birds along into a narrower sky, even when nothing is moving', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.fit(NARROW);
      expect(insideSky(flock, { width: NARROW.width + 1, height: NARROW.height + 1 })).toBe(true);
    });

    it('leaves the flock alone when the sky has not changed', () => {
      const flock = new StripFlock(WIDE, SEED);
      const before = [...flock.birds.x];
      flock.fit({ ...WIDE });
      expect([...flock.birds.x]).toEqual(before);
    });

    it('keeps a number of birds the visitor chose', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.setCount(50);
      flock.fit(NARROW);
      expect(flock.birds.count).toBe(50);
    });
  });

  describe('setCount', () => {
    it('sets the number of birds, within what the strip allows', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.setCount(200);
      expect(flock.birds.count).toBe(200);
      flock.setCount(TUNE_BIRDS.max + 1000);
      expect(flock.birds.count).toBe(TUNE_BIRDS.max);
      flock.setCount(Number.NaN);
      expect(flock.birds.count).toBe(TUNE_BIRDS.min);
    });
  });

  describe('tune', () => {
    it('changes one rule and keeps the others', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.tune('cohesion', 0);
      expect(flock.rules).toEqual({ ...DEFAULT_PARAMS, cohesion: 0 });
    });

    it('holds a rule inside its allowed range', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.tune('separation', 99);
      expect(flock.rules.separation).toBe(3);
    });

    it('ignores a value that is not a number', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.tune('neighbors', Number.NaN);
      expect(flock.rules.neighbors).toBe(DEFAULT_PARAMS.neighbors);
    });
  });

  describe('reset', () => {
    it('goes back to the untuned rules and the sky’s own number of birds', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.tune('alignment', 3);
      flock.setCount(250);
      flock.reset();
      expect(flock.rules).toEqual(DEFAULT_PARAMS);
      expect(flock.birds.count).toBe(birdsForArea(WIDE.width, WIDE.height));
    });

    it('uses the sky the flock was last fitted to', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.fit(NARROW);
      flock.setCount(250);
      flock.reset();
      expect(flock.birds.count).toBe(birdsForArea(NARROW.width, NARROW.height));
    });
  });

  describe('squeeze', () => {
    it('pulls the flock together, and then lets it spring back out', () => {
      const flock = new StripFlock(WIDE, SEED);
      const loose = spread(flock.birds);
      flock.squeeze(0);
      const afterSqueeze = fly(flock, WIDE, 0, 520);
      const tight = spread(flock.birds);
      fly(flock, WIDE, afterSqueeze, 1500);
      expect(tight).toBeLessThan(loose * 0.6);
      expect(spread(flock.birds)).toBeGreaterThan(tight * 1.5);
    });

    it('is called off when the number of birds changes under it', () => {
      const flock = new StripFlock(WIDE, SEED);
      flock.squeeze(0);
      flock.setCount(40);
      const loose = spread(flock.birds);
      fly(flock, WIDE, 0, 400);
      expect(spread(flock.birds)).toBeGreaterThan(loose * 0.6);
    });
  });

  describe('scatter', () => {
    it('sends the flock apart from its own middle', () => {
      const calm = new StripFlock(WIDE, SEED);
      const startled = new StripFlock(WIDE, SEED);
      startled.scatter(0);
      fly(calm, WIDE, 0, 400);
      fly(startled, WIDE, 0, 400);
      expect(spread(startled.birds)).toBeGreaterThan(spread(calm.birds));
    });
  });
});
