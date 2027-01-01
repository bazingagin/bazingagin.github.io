// State of the page's sampler. Every transition returns a new state; nothing is mutated.
// A region's noise level is the noisiest of three independent sources:
//   reveal   - it resolves once, shortly after it first scrolls into view;
//   scrub    - the global timestep (the slider, or a run that walks it down to 0);
//   resample - its expert being sampled again on its own.
import { expertU, regionScrubU, type RegionPlan } from './experts';
import { clamp01, clampT, T_MAX, toUnit } from './schedule';

/** How long one region takes to resolve after it is first seen. */
export const REVEAL_MS = 700;
/** How long a full run from t = T_MAX to 0 takes. */
export const RUN_MS = 1100;
export const MIN_RUN_MS = 300;
/** How long one expert takes to sample its section again. */
export const RESAMPLE_MS = 900;
/** Regions that come into view together start one after another. */
export const STAGGER_MS = 45;
export const MAX_STAGGER_MS = 270;

export interface Run {
  readonly from: number;
  readonly startedAt: number;
  readonly duration: number;
}

export interface SamplerState {
  /** Global timestep while no run is active. */
  readonly t: number;
  /** A run walks the global timestep from `from` down to 0. */
  readonly run: Run | null;
  /** Per region: when its reveal starts, or null while it has never been in view. */
  readonly revealAt: readonly (number | null)[];
  /** Expert id -> start time of that expert's own resample. */
  readonly expertRuns: Readonly<Record<string, number>>;
}

export function createSampler(regionCount: number, t: number): SamplerState {
  if (!Number.isInteger(regionCount) || regionCount < 0) {
    throw new RangeError(`denoise: region count must be a whole number >= 0, got ${regionCount}`);
  }
  return { t: clampT(t), run: null, revealAt: Array.from({ length: regionCount }, () => null), expertRuns: {} };
}

/** The global timestep right now (fractional while a run is in progress). */
export function globalT(state: SamplerState, now: number): number {
  if (!state.run) return state.t;
  const progress = clamp01((now - state.run.startedAt) / state.run.duration);
  return state.run.from * (1 - progress);
}

/** The visitor set the timestep by hand: any run stops. */
export function scrubTo(state: SamplerState, t: number): SamplerState {
  return { ...state, t: clampT(t), run: null };
}

/** Start walking the timestep down to 0, from `from` or from wherever it is now. */
export function startRun(state: SamplerState, now: number, from?: number): SamplerState {
  const start = from === undefined ? globalT(state, now) : clampT(from);
  if (start <= 0) return state;
  const duration = Math.max(MIN_RUN_MS, (RUN_MS * start) / T_MAX);
  return { ...state, t: clampT(start), run: { from: start, startedAt: now, duration } };
}

/** Regions that just came into view start resolving, one after another. */
export function markSeen(state: SamplerState, indices: readonly number[], now: number): SamplerState {
  const fresh = [...new Set(indices)].filter((i) => state.revealAt[i] === null);
  if (fresh.length === 0) return state;
  const revealAt = state.revealAt.map((at, i) => {
    const order = fresh.indexOf(i);
    return order < 0 ? at : now + Math.min(order * STAGGER_MS, MAX_STAGGER_MS);
  });
  return { ...state, revealAt };
}

/** Treat every region as revealed already (no reveal animation): for a pinned timestep or a late start. */
export function revealAll(state: SamplerState, now: number): SamplerState {
  if (state.revealAt.every((at) => at !== null)) return state;
  return { ...state, revealAt: state.revealAt.map((at) => at ?? now - REVEAL_MS) };
}

/** One expert samples its section again; the others are left alone. */
export function resampleExpert(state: SamplerState, expertId: string, now: number): SamplerState {
  return { ...state, expertRuns: { ...state.expertRuns, [expertId]: now } };
}

function runFinished(run: Run | null, now: number): boolean {
  return run !== null && now >= run.startedAt + run.duration;
}

/** Drop runs that have finished. Returns the same object when nothing changed. */
export function settle(state: SamplerState, now: number): SamplerState {
  const globalDone = runFinished(state.run, now);
  const active = Object.entries(state.expertRuns).filter(([, startedAt]) => now < startedAt + RESAMPLE_MS);
  if (!globalDone && active.length === Object.keys(state.expertRuns).length) return state;
  return {
    ...state,
    t: globalDone ? 0 : state.t,
    run: globalDone ? null : state.run,
    expertRuns: Object.fromEntries(active),
  };
}

/** True while something is still moving and another frame is needed. */
export function isAnimating(state: SamplerState, now: number): boolean {
  if (state.run && !runFinished(state.run, now)) return true;
  if (Object.values(state.expertRuns).some((startedAt) => now < startedAt + RESAMPLE_MS)) return true;
  return state.revealAt.some((at) => at !== null && now < at + REVEAL_MS);
}

/** Noise level of one region, 0 (clean) to 1 (pure noise). */
export function regionU(state: SamplerState, region: RegionPlan, expertDelay: number, now: number): number {
  const revealAt = state.revealAt[region.index];
  if (revealAt === null || revealAt === undefined) return 1;
  const reveal = 1 - clamp01((now - revealAt) / REVEAL_MS);
  const scrub = regionScrubU(expertU(toUnit(globalT(state, now)), expertDelay), region.lag);
  const resampleAt = state.expertRuns[region.expert];
  const resample = resampleAt === undefined ? 0 : regionScrubU(1 - clamp01((now - resampleAt) / RESAMPLE_MS), region.lag);
  return Math.max(reveal, scrub, resample);
}

interface Tally {
  readonly total: number;
  readonly count: number;
}

/**
 * Mean timestep per expert, for the "how far along is each expert" readouts.
 * `absent[i]` marks a region that is not on the page right now (filtered out of a list):
 * it can never come into view, so it must not hold its expert back. An expert with
 * nothing on the page reads 0.
 */
export function expertMeters(
  regions: readonly RegionPlan[],
  levels: readonly number[],
  absent: readonly boolean[] = [],
): Record<string, number> {
  const sums = regions.reduce<Record<string, Tally>>((acc, region) => {
    const previous = acc[region.expert] ?? { total: 0, count: 0 };
    const next = absent[region.index]
      ? previous
      : { total: previous.total + (levels[region.index] ?? 1), count: previous.count + 1 };
    return { ...acc, [region.expert]: next };
  }, {});
  return Object.fromEntries(
    Object.entries(sums).map(([id, { total, count }]) => [id, count === 0 ? 0 : clampT((total / count) * T_MAX)]),
  );
}
