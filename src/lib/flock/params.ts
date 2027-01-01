import type { FlockParams } from './types';

// Each starling reacts to its ~7 nearest neighbours regardless of how far away
// they are (Ballerini et al., PNAS 2008) — hence `neighbors: 7`.
export const DEFAULT_PARAMS: FlockParams = {
  separation: 1.5,
  alignment: 1.0,
  cohesion: 0.9,
  neighbors: 7,
  perception: 70,
  separationRadius: 16,
  minSpeed: 55,
  maxSpeed: 135,
  maxForce: 150,
  margin: 60,
  edgeTurn: 320,
  roostPull: 0.08,
  fleeRadius: 110,
  fleeStrength: 6,
  targetPull: 5,
  jitter: 18,
};

export const PARAM_LIMITS = {
  separation: { min: 0, max: 3, step: 0.1 },
  alignment: { min: 0, max: 3, step: 0.1 },
  cohesion: { min: 0, max: 3, step: 0.1 },
  neighbors: { min: 1, max: 12, step: 1 },
  maxSpeed: { min: 60, max: 260, step: 5 },
} as const;

export type TunableParam = keyof typeof PARAM_LIMITS;

/** Return new params with one value changed, clamped to its allowed range. */
export function withParam(params: FlockParams, name: TunableParam, value: number): FlockParams {
  const { min, max } = PARAM_LIMITS[name];
  if (!Number.isFinite(value)) return params;
  return { ...params, [name]: Math.min(max, Math.max(min, value)) };
}
