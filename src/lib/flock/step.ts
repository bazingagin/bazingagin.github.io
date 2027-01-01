// One simulation step. Three local rules per bird — separation, alignment,
// cohesion — applied to its k nearest neighbours; no bird is in charge.
import { buildGrid, nearest } from './grid';
import type { Flock, FlockParams, Rng, World } from './types';

/** Longest time step we integrate, so a paused tab does not explode the flock. */
export const MAX_DT = 1 / 30;
/** While homing in on a target, the flocking rules and the wobble are turned down to this. */
const TARGET_FLOCK_DAMPING = 0.1;
/** Birds called to a spot may fly this much faster than cruising speed to get there. */
const HOMING_SPEED_BOOST = 2.4;
const ARRIVE_RADIUS = 60;
const EPS = 1e-6;

export function allocFlock(count: number): Flock {
  return {
    count,
    x: new Float32Array(count),
    y: new Float32Array(count),
    vx: new Float32Array(count),
    vy: new Float32Array(count),
  };
}

export function createFlock(count: number, width: number, height: number, rng: Rng, speed = 90): Flock {
  const flock = allocFlock(count);
  for (let i = 0; i < count; i++) {
    const angle = rng() * Math.PI * 2;
    flock.x[i] = rng() * width;
    flock.y[i] = rng() * height;
    flock.vx[i] = Math.cos(angle) * speed;
    flock.vy[i] = Math.sin(angle) * speed;
  }
  return flock;
}

/** A flock of `count` birds: existing birds are kept, new ones are added at random. */
export function resizeFlock(flock: Flock, count: number, width: number, height: number, rng: Rng): Flock {
  if (count === flock.count) return flock;
  const fresh = createFlock(count, width, height, rng);
  const keep = Math.min(count, flock.count);
  fresh.x.set(flock.x.subarray(0, keep));
  fresh.y.set(flock.y.subarray(0, keep));
  fresh.vx.set(flock.vx.subarray(0, keep));
  fresh.vy.set(flock.vy.subarray(0, keep));
  return fresh;
}

// Steering helper: accelerate toward the velocity `maxSpeed` along (dx, dy),
// capped at `maxForce`. Result goes into the shared `steer` pair.
const steer = { x: 0, y: 0 };
function steerToward(dx: number, dy: number, vx: number, vy: number, p: FlockParams): void {
  const len = Math.hypot(dx, dy);
  if (len < EPS) {
    steer.x = 0;
    steer.y = 0;
    return;
  }
  let sx = (dx / len) * p.maxSpeed - vx;
  let sy = (dy / len) * p.maxSpeed - vy;
  const force = Math.hypot(sx, sy);
  if (force > p.maxForce) {
    sx = (sx / force) * p.maxForce;
    sy = (sy / force) * p.maxForce;
  }
  steer.x = sx;
  steer.y = sy;
}

function edgePush(pos: number, size: number, p: FlockParams): number {
  if (pos < p.margin) return p.edgeTurn * (1 - pos / p.margin);
  if (pos > size - p.margin) return -p.edgeTurn * (1 - (size - pos) / p.margin);
  return 0;
}

interface StepContext {
  readonly flock: Flock;
  readonly p: FlockParams;
  readonly world: World;
  readonly grid: ReturnType<typeof buildGrid>;
  readonly k: number;
  readonly idx: Int32Array;
  readonly dist2: Float32Array;
}

// Acceleration being accumulated for the current bird.
const acc = { x: 0, y: 0 };

/** Separation, alignment and cohesion against the k nearest neighbours. */
function addFlocking(c: StepContext, i: number, scale: number): void {
  const { flock, p } = c;
  const n = nearest(c.grid, flock, i, c.k, p.perception, c.idx, c.dist2);
  if (n === 0) return;
  const px = flock.x[i];
  const py = flock.y[i];
  const pvx = flock.vx[i];
  const pvy = flock.vy[i];
  const sepR2 = p.separationRadius * p.separationRadius;
  let avx = 0, avy = 0, cx = 0, cy = 0, sx = 0, sy = 0;
  for (let m = 0; m < n; m++) {
    const j = c.idx[m];
    avx += flock.vx[j];
    avy += flock.vy[j];
    cx += flock.x[j];
    cy += flock.y[j];
    if (c.dist2[m] < sepR2) {
      const d2 = Math.max(c.dist2[m], EPS);
      sx += (px - flock.x[j]) / d2;
      sy += (py - flock.y[j]) / d2;
    }
  }
  steerToward(avx, avy, pvx, pvy, p);
  acc.x += steer.x * p.alignment * scale;
  acc.y += steer.y * p.alignment * scale;
  steerToward(cx / n - px, cy / n - py, pvx, pvy, p);
  acc.x += steer.x * p.cohesion * scale;
  acc.y += steer.y * p.cohesion * scale;
  steerToward(sx, sy, pvx, pvy, p);
  acc.x += steer.x * p.separation * scale;
  acc.y += steer.y * p.separation * scale;
}

/** Get away from every threat in range; the closer, the harder. */
function addFlee(c: StepContext, i: number): void {
  const { flock, p } = c;
  for (const threat of c.world.threats ?? []) {
    const dx = flock.x[i] - threat.x;
    const dy = flock.y[i] - threat.y;
    const d = Math.hypot(dx, dy);
    if (d >= p.fleeRadius) continue;
    const push = p.fleeStrength * p.maxForce * (1 - d / p.fleeRadius);
    // A bird sitting exactly on the threat still needs a direction to leave in.
    acc.x += d < EPS ? push : (dx / d) * push;
    acc.y += d < EPS ? 0 : (dy / d) * push;
  }
}

/** Fly to (tx, ty), slowing down on arrival. */
function addHoming(c: StepContext, i: number, tx: number, ty: number): void {
  const { flock, p } = c;
  const dx = tx - flock.x[i];
  const dy = ty - flock.y[i];
  const d = Math.hypot(dx, dy);
  const want = p.maxSpeed * HOMING_SPEED_BOOST * Math.min(1, d / ARRIVE_RADIUS);
  acc.x += ((d < EPS ? 0 : (dx / d) * want) - flock.vx[i]) * p.targetPull;
  acc.y += ((d < EPS ? 0 : (dy / d) * want) - flock.vy[i]) * p.targetPull;
}

/** Drift back toward the roost and turn away from the edges. */
function addRoaming(c: StepContext, i: number): void {
  const { flock, p, world } = c;
  if (world.roost) {
    acc.x += (world.roost.x - flock.x[i]) * p.roostPull;
    acc.y += (world.roost.y - flock.y[i]) * p.roostPull;
  }
  acc.x += edgePush(flock.x[i], world.width, p);
  acc.y += edgePush(flock.y[i], world.height, p);
}

/** Apply the accumulated acceleration to bird `i` and write it into `out`. */
function integrate(c: StepContext, i: number, dt: number, minSpeed: number, maxSpeed: number, out: Flock): void {
  const { flock } = c;
  let nvx = flock.vx[i] + acc.x * dt;
  let nvy = flock.vy[i] + acc.y * dt;
  const speed = Math.hypot(nvx, nvy);
  if (speed > maxSpeed) {
    nvx = (nvx / speed) * maxSpeed;
    nvy = (nvy / speed) * maxSpeed;
  } else if (speed < minSpeed) {
    // Birds cannot hover: keep them moving along their current heading.
    nvx = (speed < EPS ? 1 : nvx / speed) * minSpeed;
    nvy = (speed < EPS ? 0 : nvy / speed) * minSpeed;
  }
  out.vx[i] = nvx;
  out.vy[i] = nvy;
  out.x[i] = flock.x[i] + nvx * dt;
  out.y[i] = flock.y[i] + nvy * dt;
}

/**
 * Advance the flock by `dt` seconds and return the new state. `flock` is never
 * modified; pass a spare flock of the same size as `out` to reuse its buffers.
 */
export function stepFlock(
  flock: Flock,
  params: FlockParams,
  world: World,
  dt: number,
  rng: Rng,
  out: Flock = allocFlock(flock.count),
): Flock {
  if (out === flock || out.count !== flock.count) {
    throw new Error('stepFlock: `out` must be a different flock of the same size');
  }
  const step = Math.min(Math.max(dt, 0), MAX_DT);
  const k = Math.max(1, Math.round(params.neighbors));
  const c: StepContext = {
    flock,
    p: params,
    world,
    grid: buildGrid(flock, params.perception, world.width, world.height),
    k,
    idx: new Int32Array(k),
    dist2: new Float32Array(k),
  };
  const targets = world.targets && world.targets.length >= flock.count * 2 ? world.targets : null;

  for (let i = 0; i < flock.count; i++) {
    const tx = targets ? targets[i * 2] : NaN;
    const ty = targets ? targets[i * 2 + 1] : NaN;
    const hasTarget = !Number.isNaN(tx) && !Number.isNaN(ty);
    const calm = hasTarget ? TARGET_FLOCK_DAMPING : 1;
    acc.x = (rng() - 0.5) * 2 * params.jitter * calm;
    acc.y = (rng() - 0.5) * 2 * params.jitter * calm;
    addFlocking(c, i, calm);
    addFlee(c, i);
    if (hasTarget) addHoming(c, i, tx, ty);
    else addRoaming(c, i);
    // A bird called to a spot may hurry there, then slow right down to hold it.
    if (hasTarget) integrate(c, i, step, 0, params.maxSpeed * HOMING_SPEED_BOOST, out);
    else integrate(c, i, step, params.minSpeed, params.maxSpeed, out);
  }
  return out;
}
