import { describe, expect, it } from 'vitest';
import { BEATS_PER_CYCLE, GLIDE_SHARE, birdPhase, cycleSeconds, wingSpread } from './wing';

const BIRDS = Array.from({ length: 200 }, (_, i) => i);
const TIMES = Array.from({ length: 400 }, (_, i) => i * 0.0173);

describe('birdPhase', () => {
  it('gives every bird a stable offset in [0, 1)', () => {
    for (const i of BIRDS) {
      expect(birdPhase(i)).toBeGreaterThanOrEqual(0);
      expect(birdPhase(i)).toBeLessThan(1);
      expect(birdPhase(i)).toBe(birdPhase(i));
    }
  });

  it('spreads neighbours in the array far apart, so the flock never flaps in unison', () => {
    const gaps = BIRDS.slice(1).map((i) => Math.abs(birdPhase(i) - birdPhase(i - 1)));
    expect(Math.min(...gaps)).toBeGreaterThan(0.2);
  });
});

describe('wingSpread', () => {
  it('stays between folded (0) and fully open (1)', () => {
    for (const i of BIRDS.slice(0, 20)) {
      for (const t of TIMES) {
        expect(wingSpread(t, i)).toBeGreaterThanOrEqual(0);
        expect(wingSpread(t, i)).toBeLessThanOrEqual(1);
      }
    }
  });

  it('repeats after one flap-and-glide cycle', () => {
    for (const i of [0, 1, 7, 42]) {
      for (const t of [0, 0.31, 1.7]) {
        expect(wingSpread(t + cycleSeconds(i), i)).toBeCloseTo(wingSpread(t, i), 5);
      }
    }
  });

  it('beats the wings the set number of times, then glides with them held open', () => {
    const period = cycleSeconds(0);
    const start = -birdPhase(0) * period; // the moment bird 0 begins a cycle
    const samples = Array.from({ length: 2000 }, (_, k) => wingSpread(start + (k / 2000) * period, 0));
    const downstrokes = samples.filter((s, k) => k > 0 && s < 0.5 && samples[k - 1] >= 0.5).length;
    expect(downstrokes).toBe(BEATS_PER_CYCLE);
    const glide = samples.slice(Math.ceil(2000 * (1 - GLIDE_SHARE)) + 1);
    expect(Math.min(...glide)).toBeCloseTo(1, 5);
  });

  it('moves smoothly: no jump between two frames', () => {
    const frame = 1 / 60;
    for (const i of [0, 3, 11]) {
      for (const t of TIMES) {
        expect(Math.abs(wingSpread(t + frame, i) - wingSpread(t, i))).toBeLessThan(0.35);
      }
    }
  });

  it('has birds in different poses at the same instant', () => {
    const poses = BIRDS.map((i) => wingSpread(1.234, i));
    expect(Math.max(...poses) - Math.min(...poses)).toBeGreaterThan(0.8);
  });

  it('copes with times that are not finite', () => {
    expect(wingSpread(Number.NaN, 3)).toBe(1);
    expect(wingSpread(Number.POSITIVE_INFINITY, 3)).toBe(1);
  });
});
