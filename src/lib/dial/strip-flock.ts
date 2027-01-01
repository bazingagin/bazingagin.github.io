// The flock under the name on the dial page, apart from the canvas it is drawn on: the
// birds, the rules a visitor has tuned, and what the dial does to it (a squeeze it
// springs back from). Built on the simulation in src/lib/flock, which reuses its
// buffers from step to step; nothing here touches the page.
import { DEFAULT_PARAMS, withParam, type TunableParam } from '../flock/params';
import { seededRng } from '../flock/rng';
import { wanderingRoost } from '../flock/roost';
import { centroid } from '../flock/stats';
import { allocFlock, createFlock, resizeFlock, stepFlock } from '../flock/step';
import type { Flock, FlockParams, Point, Rng } from '../flock/types';
import { birdsForArea, clampBirds, gatherAt, rescaleFlock, stripParams, type Sky } from './flock-state';

/** Every bird is called to `point` until `until` (the squeeze), then flees it until `springUntil`. */
interface Press {
  readonly point: Point;
  readonly targets: Float32Array | null;
  readonly until: number;
  readonly springUntil: number;
}

const SQUEEZE_MS = 560;
const SPRING_MS = 640;
/** While springing back, birds flee the middle from this many times further away. */
const SPRING_REACH = 3;
/** Steps flown before the first frame, so the page opens on a flock and not on scattered birds. */
const WARMUP_STEPS = 150;
const WARMUP_DT = 1 / 30;

export class StripFlock {
  private readonly rng: Rng;
  /** The whole strip, as last measured (a step may be given less of it: see advance). */
  private sky: Sky;
  private flock: Flock;
  private spare: Flock;
  /** The rules as the visitor has set them, in the big sky's units (see stripParams). */
  private tuned: FlockParams = DEFAULT_PARAMS;
  private params: FlockParams = stripParams(DEFAULT_PARAMS);
  /** A number of birds the visitor asked for; until then the strip's size decides. */
  private chosenCount: number | null = null;
  private seconds = 0;
  private press: Press | null = null;

  /** `seed` makes a flock repeatable (for tests); by default every visit gets its own. */
  constructor(sky: Sky, seed: number = Date.now()) {
    this.rng = seededRng(seed);
    this.sky = sky;
    this.flock = createFlock(birdsForArea(sky.width, sky.height), sky.width, sky.height, this.rng);
    this.spare = allocFlock(this.flock.count);
    for (let step = 0; step < WARMUP_STEPS; step += 1) this.advance(WARMUP_DT, 0, sky, null);
  }

  get birds(): Flock {
    return this.flock;
  }

  /** Seconds flown so far (drives the wing beat). */
  get time(): number {
    return this.seconds;
  }

  get rules(): FlockParams {
    return this.tuned;
  }

  /**
   * Fly on for `dt` seconds. `open` is the part of the strip the birds may use just now
   * (less than all of it while the note lies over the bottom); `now` is the clock a
   * squeeze runs on.
   */
  advance(dt: number, now: number, open: Sky, hawk: Point | null): void {
    this.seconds += dt;
    if (this.press && now >= this.press.springUntil) this.press = null;
    const press = this.press;
    const springing = press !== null && now >= press.until;
    const world = {
      ...open,
      roost: wanderingRoost(this.seconds, open.width, open.height),
      threats: [hawk, press && springing ? press.point : null].filter((point): point is Point => point !== null),
      targets: press && !springing ? press.targets : null,
    };
    const params = springing ? { ...this.params, fleeRadius: this.params.fleeRadius * SPRING_REACH } : this.params;
    const next = stepFlock(this.flock, params, world, dt, this.rng, this.spare);
    this.spare = this.flock;
    this.flock = next;
  }

  /**
   * The strip has a new size: bring the birds along to the same places in it (a flock
   * that is standing still would otherwise be left outside a narrower strip), and
   * match their number to it unless the visitor has chosen one.
   */
  fit(sky: Sky): void {
    const moved = rescaleFlock(this.flock, this.sky, sky);
    if (moved !== this.flock) this.press = null;
    this.flock = moved;
    this.sky = sky;
    if (this.chosenCount === null) this.resize(birdsForArea(sky.width, sky.height));
  }

  setCount(count: number): void {
    this.chosenCount = clampBirds(count);
    this.resize(this.chosenCount);
  }

  tune(name: TunableParam, value: number): void {
    this.tuned = withParam(this.tuned, name, value);
    this.params = stripParams(this.tuned);
  }

  /** Back to the flock as the page first showed it: untuned, as many birds as the strip has room for. */
  reset(): void {
    this.tuned = DEFAULT_PARAMS;
    this.params = stripParams(DEFAULT_PARAMS);
    this.chosenCount = null;
    this.resize(birdsForArea(this.sky.width, this.sky.height));
  }

  /** Pull the flock into a ball, then let it spring back. */
  squeeze(now: number): void {
    const point = centroid(this.flock);
    this.press = { point, targets: gatherAt(this.flock.count, point), until: now + SQUEEZE_MS, springUntil: now + SQUEEZE_MS + SPRING_MS };
  }

  /** Send the flock flying apart from its own middle. */
  scatter(now: number): void {
    this.press = { point: centroid(this.flock), targets: null, until: now, springUntil: now + SPRING_MS };
  }

  private resize(count: number): void {
    if (count === this.flock.count) return;
    this.flock = resizeFlock(this.flock, count, this.sky.width, this.sky.height, this.rng);
    this.spare = allocFlock(count);
    this.press = null;
  }
}
