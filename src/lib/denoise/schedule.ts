// Timesteps and the noise schedule for the "Denoise" page.
// t runs from T_MAX (pure noise) down to 0 (the finished page), as in a diffusion sampler.

export const T_MAX = 1000;

/** "s" in the cosine schedule of Nichol & Dhariwal (2021): keeps the first steps from being too abrupt. */
const COSINE_OFFSET = 0.008;
const MAX_BLUR_PX = 7;
/** Blur falls off with the cube of the noise level, so text sharpens well before the grain is gone. */
const BLUR_POWER = 3;
const T_DIGITS = 4;
const VISUAL_PRECISION = 1000;
const PINNED_T_PATTERN = /^\d{1,4}$/;

export interface Visuals {
  /** 0..1: how much of the content is covered by the paper colour. */
  readonly veil: number;
  /** 0..1: opacity of the grain layer. */
  readonly grain: number;
  /** Blur radius in CSS pixels. */
  readonly blur: number;
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

/** Any number -> a whole timestep in 0..T_MAX. Values that are not finite count as "finished". */
export function clampT(t: number): number {
  if (!Number.isFinite(t)) return 0;
  return Math.min(T_MAX, Math.max(0, Math.round(t)));
}

/** Timestep -> 0..1 (1 = pure noise). */
export function toUnit(t: number): number {
  return clamp01(t / T_MAX);
}

/** Fixed-width readout, e.g. 47 -> "0047". */
export function formatT(t: number): string {
  return String(clampT(t)).padStart(T_DIGITS, '0');
}

/** `?t=500` pins the page at a timestep. Returns null unless it is a whole number in range. */
export function parsePinnedT(search: string): number | null {
  const raw = new URLSearchParams(search).get('t');
  if (raw === null || !PINNED_T_PATTERN.test(raw)) return null;
  const value = Number(raw);
  return value <= T_MAX ? value : null;
}

function cosineSquared(u: number): number {
  return Math.cos(((u + COSINE_OFFSET) / (1 + COSINE_OFFSET)) * (Math.PI / 2)) ** 2;
}

/** Cumulative signal level (alpha-bar) at u = t / T_MAX: 1 at u=0, 0 at u=1. */
export function alphaBar(u: number): number {
  return clamp01(cosineSquared(clamp01(u)) / cosineSquared(0));
}

function round(value: number): number {
  return Math.round(value * VISUAL_PRECISION) / VISUAL_PRECISION;
}

/**
 * What a region looks like at u = t / T_MAX, following x_t = sqrt(a) * x_0 + sqrt(1 - a) * noise:
 * the content keeps sqrt(a) of its contrast and the grain is drawn at sqrt(1 - a).
 */
export function visualsAt(u: number): Visuals {
  const a = alphaBar(u);
  const grain = Math.sqrt(1 - a);
  return {
    veil: round(1 - Math.sqrt(a)),
    grain: round(grain),
    blur: round(MAX_BLUR_PX * grain ** BLUR_POWER),
  };
}
