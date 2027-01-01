// The starling flock on the dial page, as data: how many birds fit, what their state
// is in bytes (so gzip can be asked what it makes of it), and how to say the answer.
import { DEFAULT_PARAMS, PARAM_LIMITS, type TunableParam } from '../flock/params';
import type { Flock, FlockParams, Point } from '../flock/types';
import { plural } from './labels';
import { describeSaving, formatBytes, type CompressionStats } from './stats';

/** A piece of sky, in CSS pixels. */
export interface Sky {
  readonly width: number;
  readonly height: number;
}

/** A bird is four 32-bit floats: x, y and its velocity. */
const VALUES_PER_BIRD = 4;
export const BYTES_PER_BIRD = VALUES_PER_BIRD * Float32Array.BYTES_PER_ELEMENT;
/** One bird for this many square pixels of sky. */
const AREA_PER_BIRD = 900;
export const MIN_BIRDS = 36;
export const MAX_BIRDS = 160;
/** What a visitor may set the number of birds to (the strip's own pick always fits inside). */
export const TUNE_BIRDS = { min: 10, max: 300, step: 1 } as const;

/** The big-sky flock, scaled down to a strip: slower, closer together, a narrower border. */
export const STRIP_PARAMS: FlockParams = {
  ...DEFAULT_PARAMS,
  perception: 46,
  separationRadius: 12,
  minSpeed: 26,
  maxSpeed: 64,
  maxForce: 80,
  margin: 20,
  edgeTurn: 240,
  roostPull: 0.1,
  fleeRadius: 64,
  jitter: 10,
};
const SPEED_SCALE = STRIP_PARAMS.maxSpeed / DEFAULT_PARAMS.maxSpeed;

/** The flock's whole state as bytes: every x, then every y, then the velocities. */
export function flockBytes(flock: Flock): Uint8Array<ArrayBuffer> {
  const values = new Float32Array(flock.count * VALUES_PER_BIRD);
  [flock.x, flock.y, flock.vx, flock.vy].forEach((column, index) => {
    values.set(column.subarray(0, flock.count), index * flock.count);
  });
  return new Uint8Array(values.buffer);
}

/** How many birds to fly in a sky of this size (CSS pixels). */
export function birdsForArea(width: number, height: number): number {
  if (!(width > 0) || !(height > 0)) return MIN_BIRDS;
  return Math.min(MAX_BIRDS, Math.max(MIN_BIRDS, Math.round((width * height) / AREA_PER_BIRD)));
}

/** Targets that call every bird to one point, in the [x0, y0, x1, y1, …] form a flock step takes. */
export function gatherAt(count: number, point: Point): Float32Array {
  if (!Number.isInteger(count) || count < 0) throw new RangeError(`gatherAt: ${count} is not a number of birds`);
  return Float32Array.from({ length: count * 2 }, (_, index) => (index % 2 === 0 ? point.x : point.y));
}

/** "96 starlings · 1,536 B → 1,460 B gzipped (saves 5%)". */
export function describeFlockState(count: number, stats: CompressionStats): string {
  const verdict = describeSaving(stats).replace(/^gzip /, '');
  return `${plural(count, 'starling')} · ${formatBytes(stats.rawBytes)} → ${formatBytes(stats.gzipBytes)} gzipped (${verdict})`;
}

/**
 * The strip's flock for a set of tuned rules. A visitor tunes the rules in the big
 * sky's own units, as in GinOS: the rule weights and the neighbour count carry over as
 * they are, the speed is scaled to the strip, and nothing else is theirs to change.
 */
export function stripParams(tuned: FlockParams): FlockParams {
  return {
    ...STRIP_PARAMS,
    separation: tuned.separation,
    alignment: tuned.alignment,
    cohesion: tuned.cohesion,
    neighbors: tuned.neighbors,
    maxSpeed: Math.max(STRIP_PARAMS.minSpeed, tuned.maxSpeed * SPEED_SCALE),
  };
}

/** A number of birds a visitor asked for, as a whole number the strip allows. */
export function clampBirds(count: number): number {
  if (!Number.isFinite(count)) return TUNE_BIRDS.min;
  return Math.min(TUNE_BIRDS.max, Math.max(TUNE_BIRDS.min, Math.round(count)));
}

/** Whether `name` is one of the rules a visitor may tune. */
export function isTunable(name: string | undefined): name is TunableParam {
  return name !== undefined && Object.hasOwn(PARAM_LIMITS, name);
}

function requireSky(sky: Sky, name: string): void {
  if (!(sky.width > 0) || !(sky.height > 0)) throw new RangeError(`rescaleFlock: ${name} has no size (${sky.width} × ${sky.height})`);
}

/**
 * The same flock in a sky of another size: every bird at the same place in proportion,
 * flying as it was. Returns the flock it was given when the size has not changed, and
 * never alters it.
 */
export function rescaleFlock(flock: Flock, from: Sky, to: Sky): Flock {
  requireSky(from, 'the old sky');
  requireSky(to, 'the new sky');
  if (from.width === to.width && from.height === to.height) return flock;
  const across = to.width / from.width;
  const down = to.height / from.height;
  return { count: flock.count, x: flock.x.map((x) => x * across), y: flock.y.map((y) => y * down), vx: flock.vx.slice(), vy: flock.vy.slice() };
}
