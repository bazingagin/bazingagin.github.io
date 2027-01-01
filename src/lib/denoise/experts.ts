// "Many independent experts": every section of the page is denoised by its own expert,
// with its own seed and its own place in the schedule, so regions resolve independently.
import { seededRng, shuffled } from './rng';
import { clamp01 } from './schedule';

/** Share of the global schedule over which the experts' starts are spread. */
export const EXPERT_SPREAD = 0.3;
/** Share of an expert's own schedule over which its regions' starts are spread. */
export const REGION_SPREAD = 0.15;
/** Odd 32-bit constant (2^32 / golden ratio) used to derive well-separated seeds. */
const SEED_STRIDE = 0x9e3779b9;

export interface ExpertPlan {
  readonly id: string;
  /** 0..EXPERT_SPREAD: how far into the global schedule this expert starts resolving. */
  readonly delay: number;
  /** Seed for this expert's own noise. */
  readonly seed: number;
}

export interface RegionPlan {
  readonly index: number;
  /** Id of the expert that owns this region. */
  readonly expert: string;
  /** 0..REGION_SPREAD: how far into its expert's schedule this region starts resolving. */
  readonly lag: number;
}

/**
 * Shift a schedule: something that starts `delay` late still reaches both ends,
 * pure noise at u=1 and clean at u=0, but is noisier in between.
 */
function staggered(u: number, delay: number, spread: number): number {
  const progress = 1 - clamp01(u);
  const start = Math.min(spread, Math.max(0, delay));
  return 1 - clamp01((progress - start) / (1 - spread));
}

/** Decide, from one seed, in which order the experts start and what noise each one uses. */
export function planExperts(ids: readonly string[], seed: number): ExpertPlan[] {
  const order = shuffled(ids.map((_, i) => i), seededRng(seed));
  const lastRank = Math.max(1, ids.length - 1);
  return ids.map((id, i) => ({
    id,
    delay: (EXPERT_SPREAD * order.indexOf(i)) / lastRank,
    seed: (seed + Math.imul(i + 1, SEED_STRIDE)) >>> 0,
  }));
}

/** One entry per region, in page order; `experts[i]` is the expert id of region i. */
export function planRegions(experts: readonly string[], seed: number): RegionPlan[] {
  const rng = seededRng(seed);
  return experts.map((expert, index) => ({ index, expert, lag: rng() * REGION_SPREAD }));
}

/** An expert's own noise level (0..1) at global level u. */
export function expertU(u: number, delay: number): number {
  return staggered(u, delay, EXPERT_SPREAD);
}

/** A region's noise level (0..1) at its expert's level u. */
export function regionScrubU(u: number, lag: number): number {
  return staggered(u, lag, REGION_SPREAD);
}
