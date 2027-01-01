// Shared types for the starling flock (boids) simulation.
// Positions are in CSS pixels, velocities in px/second.

export interface Flock {
  readonly count: number;
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
}

export interface Point {
  readonly x: number;
  readonly y: number;
}

/** Everything outside the birds that a step depends on. */
export interface World {
  readonly width: number;
  readonly height: number;
  /** A point the flock is gently drawn to (keeps it on screen). */
  readonly roost?: Point | null;
  /** Things to flee from — the visitor's pointer plays the hawk. */
  readonly threats?: readonly Point[];
  /** Optional goal per bird as [x0, y0, x1, y1, ...]; NaN means "fly free". */
  readonly targets?: Float32Array | null;
}

export interface FlockParams {
  /** Rule weights (0 switches a rule off). */
  readonly separation: number;
  readonly alignment: number;
  readonly cohesion: number;
  /** How many nearest neighbours each bird pays attention to. */
  readonly neighbors: number;
  /** Neighbours further away than this are ignored (px). */
  readonly perception: number;
  /** Birds closer than this push apart (px). */
  readonly separationRadius: number;
  readonly minSpeed: number;
  readonly maxSpeed: number;
  /** Cap on any single steering force (px/s²). */
  readonly maxForce: number;
  /** Width of the soft border that turns birds back (px). */
  readonly margin: number;
  readonly edgeTurn: number;
  /** Spring constant of the pull toward the roost (1/s²). */
  readonly roostPull: number;
  readonly fleeRadius: number;
  /** Flee force as a multiple of maxForce. */
  readonly fleeStrength: number;
  /** How firmly a bird homes in on its target, if it has one. */
  readonly targetPull: number;
  /** Random wobble (px/s²). */
  readonly jitter: number;
}

export type Rng = () => number;
