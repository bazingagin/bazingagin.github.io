import { describe, expect, it } from 'vitest';
import { EXPERT_SPREAD, expertU, planExperts, planRegions, REGION_SPREAD, regionScrubU } from './experts';

const IDS = ['about', 'papers', 'projects', 'blog', 'contact'] as const;

describe('planExperts', () => {
  it('gives every expert its own seed and a distinct start offset', () => {
    const plan = planExperts(IDS, 11);
    expect(plan.map((e) => e.id)).toEqual([...IDS]);
    expect(new Set(plan.map((e) => e.seed)).size).toBe(IDS.length);
    expect(new Set(plan.map((e) => e.delay)).size).toBe(IDS.length);
    plan.forEach((e) => {
      expect(e.delay).toBeGreaterThanOrEqual(0);
      expect(e.delay).toBeLessThanOrEqual(EXPERT_SPREAD);
    });
  });

  it('is reproducible for a seed and changes with it', () => {
    expect(planExperts(IDS, 5)).toEqual(planExperts(IDS, 5));
    const orders = [1, 2, 3, 4, 5, 6].map((seed) => planExperts(IDS, seed).map((e) => e.delay).join());
    expect(new Set(orders).size).toBeGreaterThan(1);
  });

  it('handles one expert and none', () => {
    expect(planExperts([], 1)).toEqual([]);
    expect(planExperts(['solo'], 1)[0].delay).toBe(0);
  });
});

describe('expertU', () => {
  it('every expert is pure noise at t=T and clean at t=0', () => {
    planExperts(IDS, 3).forEach((expert) => {
      expect(expertU(1, expert.delay)).toBe(1);
      expect(expertU(0, expert.delay)).toBe(0);
    });
  });

  it('experts with a later start are still noisier part-way through', () => {
    expect(expertU(0.6, EXPERT_SPREAD)).toBeGreaterThan(expertU(0.6, 0));
  });

  it('never leaves 0..1, even for out-of-range input', () => {
    [-1, 0, 0.3, 1, 4].forEach((u) => {
      const value = expertU(u, 0.2);
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThanOrEqual(1);
    });
  });
});

describe('planRegions', () => {
  it('numbers regions in order and keeps their expert', () => {
    const regions = planRegions(['about', 'about', 'papers'], 8);
    expect(regions.map((r) => r.index)).toEqual([0, 1, 2]);
    expect(regions.map((r) => r.expert)).toEqual(['about', 'about', 'papers']);
  });

  it('gives each region a small reproducible lag', () => {
    const regions = planRegions(Array.from({ length: 30 }, () => 'papers'), 8);
    regions.forEach((r) => {
      expect(r.lag).toBeGreaterThanOrEqual(0);
      expect(r.lag).toBeLessThanOrEqual(REGION_SPREAD);
    });
    expect(new Set(regions.map((r) => r.lag)).size).toBeGreaterThan(10);
    expect(planRegions(['a', 'b'], 8)).toEqual(planRegions(['a', 'b'], 8));
  });
});

describe('regionScrubU', () => {
  it('matches the ends for any lag', () => {
    [0, REGION_SPREAD / 2, REGION_SPREAD].forEach((lag) => {
      expect(regionScrubU(1, lag)).toBe(1);
      expect(regionScrubU(0, lag)).toBe(0);
    });
  });

  it('lagging regions resolve later', () => {
    expect(regionScrubU(0.5, REGION_SPREAD)).toBeGreaterThan(regionScrubU(0.5, 0));
  });
});
