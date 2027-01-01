import { describe, expect, it } from 'vitest';
import type { RegionPlan } from './experts';
import {
  createSampler,
  expertMeters,
  globalT,
  isAnimating,
  markSeen,
  MAX_STAGGER_MS,
  MIN_RUN_MS,
  regionU,
  resampleExpert,
  RESAMPLE_MS,
  REVEAL_MS,
  revealAll,
  RUN_MS,
  scrubTo,
  settle,
  STAGGER_MS,
  startRun,
} from './sampler';

const region = (index: number, expert = 'about', lag = 0): RegionPlan => ({ index, expert, lag });

describe('createSampler', () => {
  it('starts with nothing seen and no runs', () => {
    const state = createSampler(3, 1000);
    expect(state.t).toBe(1000);
    expect(state.run).toBeNull();
    expect(state.revealAt).toEqual([null, null, null]);
    expect(state.expertRuns).toEqual({});
  });

  it('validates the region count and the timestep', () => {
    expect(() => createSampler(-1, 0)).toThrow(RangeError);
    expect(() => createSampler(1.5, 0)).toThrow(RangeError);
    expect(createSampler(0, 99999).t).toBe(1000);
  });
});

describe('scrubTo', () => {
  it('sets the timestep and cancels a run, without touching the old state', () => {
    const running = startRun(createSampler(1, 1000), 0);
    const scrubbed = scrubTo(running, 420);
    expect(scrubbed.t).toBe(420);
    expect(scrubbed.run).toBeNull();
    expect(running.run).not.toBeNull();
    expect(scrubbed).not.toBe(running);
  });

  it('clamps bad input', () => {
    expect(scrubTo(createSampler(1, 0), -50).t).toBe(0);
    expect(scrubTo(createSampler(1, 0), Number.NaN).t).toBe(0);
  });
});

describe('startRun / globalT', () => {
  it('walks the timestep from where it was down to 0', () => {
    const state = startRun(createSampler(1, 1000), 100);
    expect(globalT(state, 100)).toBe(1000);
    expect(globalT(state, 100 + RUN_MS / 2)).toBeCloseTo(500, 5);
    expect(globalT(state, 100 + RUN_MS)).toBe(0);
    expect(globalT(state, 100 + RUN_MS * 3)).toBe(0);
  });

  it('takes less time from part-way, but never less than the minimum', () => {
    expect(startRun(createSampler(1, 500), 0).run?.duration).toBeCloseTo(RUN_MS / 2, 5);
    expect(startRun(createSampler(1, 10), 0).run?.duration).toBe(MIN_RUN_MS);
  });

  it('can restart from pure noise', () => {
    const state = startRun(createSampler(1, 0), 0, 1000);
    expect(globalT(state, 0)).toBe(1000);
  });

  it('does nothing when the page is already clean', () => {
    const clean = createSampler(1, 0);
    expect(startRun(clean, 0)).toBe(clean);
  });

  it('continues from the current point when a run is restarted mid-way', () => {
    const first = startRun(createSampler(1, 1000), 0);
    const second = startRun(first, RUN_MS / 2);
    expect(globalT(second, RUN_MS / 2)).toBeCloseTo(500, 5);
  });
});

describe('markSeen', () => {
  it('staggers regions that arrive together', () => {
    const state = markSeen(createSampler(4, 0), [0, 2, 3], 1000);
    expect(state.revealAt).toEqual([1000, null, 1000 + STAGGER_MS, 1000 + 2 * STAGGER_MS]);
  });

  it('caps the stagger so a long list still finishes quickly', () => {
    const many = Array.from({ length: 40 }, (_, i) => i);
    const state = markSeen(createSampler(40, 0), many, 0);
    expect(Math.max(...state.revealAt.map((at) => at ?? 0))).toBe(MAX_STAGGER_MS);
  });

  it('ignores regions already seen, unknown indices and empty input', () => {
    const once = markSeen(createSampler(2, 0), [0], 10);
    expect(markSeen(once, [0], 500)).toBe(once);
    expect(markSeen(once, [7, -1], 500)).toBe(once);
    expect(markSeen(once, [], 500)).toBe(once);
    expect(markSeen(once, [0, 1], 500).revealAt).toEqual([10, 500]);
  });
});

describe('revealAll', () => {
  it('makes every unseen region already resolved, and keeps reveals in progress', () => {
    const started = markSeen(createSampler(3, 0), [1], 100);
    const all = revealAll(started, 200);
    expect(all.revealAt[1]).toBe(100);
    expect(regionU(all, region(0), 0, 200)).toBe(0);
    expect(regionU(all, region(2), 0, 200)).toBe(0);
    expect(started.revealAt).toEqual([null, 100, null]);
  });

  it('returns the same object when everything has been seen', () => {
    const seen = markSeen(createSampler(1, 0), [0], 0);
    expect(revealAll(seen, 50)).toBe(seen);
  });
});

describe('regionU', () => {
  it('is pure noise until the region has been seen', () => {
    expect(regionU(createSampler(1, 0), region(0), 0, 5000)).toBe(1);
  });

  it('resolves within the reveal time once seen', () => {
    const state = markSeen(createSampler(1, 0), [0], 0);
    expect(regionU(state, region(0), 0, 0)).toBe(1);
    expect(regionU(state, region(0), 0, REVEAL_MS / 2)).toBeCloseTo(0.5, 5);
    expect(regionU(state, region(0), 0, REVEAL_MS)).toBe(0);
  });

  it('follows the scrubber for regions that have been revealed', () => {
    const seen = markSeen(createSampler(1, 0), [0], 0);
    const scrubbed = scrubTo(seen, 1000);
    expect(regionU(scrubbed, region(0), 0, REVEAL_MS * 2)).toBe(1);
    expect(regionU(scrubTo(seen, 0), region(0), 0, REVEAL_MS * 2)).toBe(0);
  });

  it('takes the noisiest of reveal and scrub', () => {
    const state = scrubTo(markSeen(createSampler(1, 0), [0], 0), 600);
    const late = regionU(state, region(0), 0, REVEAL_MS * 2);
    expect(late).toBeGreaterThan(0);
    expect(regionU(state, region(0), 0, 0)).toBe(1);
    expect(regionU(state, region(0), 0, REVEAL_MS * 0.1)).toBeGreaterThan(late);
  });

  it('lets experts differ at the same global timestep', () => {
    const state = scrubTo(markSeen(createSampler(2, 0), [0, 1], -REVEAL_MS * 2), 500);
    const early = regionU(state, region(0, 'about'), 0, 0);
    const late = regionU(state, region(1, 'papers'), 0.3, 0);
    expect(late).toBeGreaterThan(early);
  });
});

describe('resampleExpert', () => {
  const seenBoth = markSeen(createSampler(2, 0), [0, 1], -10_000);

  it('re-noises only that expert, then resolves it', () => {
    const state = resampleExpert(seenBoth, 'papers', 0);
    expect(regionU(state, region(0, 'about'), 0, 0)).toBe(0);
    expect(regionU(state, region(1, 'papers'), 0, 0)).toBe(1);
    expect(regionU(state, region(1, 'papers'), 0, RESAMPLE_MS / 2)).toBeGreaterThan(0);
    expect(regionU(state, region(1, 'papers'), 0, RESAMPLE_MS)).toBe(0);
  });

  it('does not mutate the previous state', () => {
    resampleExpert(seenBoth, 'papers', 0);
    expect(seenBoth.expertRuns).toEqual({});
  });
});

describe('settle / isAnimating', () => {
  it('reports animation while a run, a reveal or an expert run is active', () => {
    const idle = createSampler(1, 0);
    expect(isAnimating(idle, 0)).toBe(false);
    expect(isAnimating(startRun(createSampler(1, 1000), 0), RUN_MS - 1)).toBe(true);
    expect(isAnimating(markSeen(idle, [0], 0), REVEAL_MS - 1)).toBe(true);
    expect(isAnimating(markSeen(idle, [0], 0), REVEAL_MS + 1)).toBe(false);
    expect(isAnimating(resampleExpert(idle, 'blog', 0), RESAMPLE_MS - 1)).toBe(true);
  });

  it('a parked timestep is not an animation', () => {
    expect(isAnimating(scrubTo(createSampler(1, 0), 600), 0)).toBe(false);
  });

  it('drops finished runs and lands on t=0', () => {
    const running = resampleExpert(startRun(createSampler(1, 1000), 0), 'blog', 0);
    const during = settle(running, RUN_MS / 2);
    expect(during.run).not.toBeNull();
    const done = settle(running, RUN_MS + RESAMPLE_MS);
    expect(done.run).toBeNull();
    expect(done.t).toBe(0);
    expect(done.expertRuns).toEqual({});
    expect(isAnimating(done, RUN_MS + RESAMPLE_MS)).toBe(false);
  });

  it('returns the same object when there is nothing to drop', () => {
    const idle = createSampler(2, 0);
    expect(settle(idle, 123)).toBe(idle);
  });

  it('drops only the expert runs that have finished', () => {
    const early = resampleExpert(createSampler(1, 0), 'about', 0);
    const both = resampleExpert(early, 'blog', RESAMPLE_MS / 2);
    const settled = settle(both, RESAMPLE_MS + 1);
    expect(settled.expertRuns).toEqual({ blog: RESAMPLE_MS / 2 });
    expect(isAnimating(settled, RESAMPLE_MS + 1)).toBe(true);
  });
});

describe('expertMeters', () => {
  it('reports the mean timestep of each expert', () => {
    const regions = [region(0, 'about'), region(1, 'about'), region(2, 'papers')];
    expect(expertMeters(regions, [0, 1, 0.25])).toEqual({ about: 500, papers: 250 });
  });

  it('treats a missing level as unresolved', () => {
    expect(expertMeters([region(0, 'about')], [])).toEqual({ about: 1000 });
  });

  it('leaves regions that are not on the page out of the mean', () => {
    const regions = [region(0, 'papers'), region(1, 'papers'), region(2, 'papers')];
    expect(expertMeters(regions, [0, 1, 0], [false, true, false])).toEqual({ papers: 0 });
    expect(expertMeters(regions, [0, 1, 1], [false, true, false])).toEqual({ papers: 500 });
  });

  it('reads 0 for an expert with nothing left on the page', () => {
    expect(expertMeters([region(0, 'papers')], [1], [true])).toEqual({ papers: 0 });
  });
});
