import { describe, expect, it } from 'vitest';
import { buildGrid, nearest } from './grid';
import { DEFAULT_PARAMS, withParam } from './params';
import { wanderingRoost } from './roost';
import { seededRng } from './rng';
import { assignTargets, pickPoints } from './shapes';
import { centroid, polarization, spread } from './stats';
import { MAX_DT, allocFlock, createFlock, resizeFlock, stepFlock } from './step';
import type { Flock, FlockParams, World } from './types';

const WORLD: World = { width: 800, height: 600 };
const QUIET: FlockParams = { ...DEFAULT_PARAMS, jitter: 0, roostPull: 0, edgeTurn: 0 };
const ONLY = (rule: Partial<FlockParams>): FlockParams => ({ ...QUIET, separation: 0, alignment: 0, cohesion: 0, ...rule });

function flockOf(birds: Array<[number, number, number, number]>): Flock {
  const f = allocFlock(birds.length);
  birds.forEach(([x, y, vx, vy], i) => {
    f.x[i] = x;
    f.y[i] = y;
    f.vx[i] = vx;
    f.vy[i] = vy;
  });
  return f;
}

function run(flock: Flock, params: FlockParams, world: World, steps: number, seed = 1): Flock {
  const rng = seededRng(seed);
  let state = flock;
  for (let s = 0; s < steps; s++) state = stepFlock(state, params, world, 1 / 60, rng);
  return state;
}

describe('seededRng', () => {
  it('is reproducible and stays in [0, 1)', () => {
    const a = seededRng(42);
    const b = seededRng(42);
    const values = Array.from({ length: 200 }, () => a());
    expect(values).toEqual(Array.from({ length: 200 }, () => b()));
    expect(values.every((v) => v >= 0 && v < 1)).toBe(true);
    expect(seededRng(43)()).not.toBe(values[0]);
  });
});

describe('createFlock / resizeFlock', () => {
  it('places every bird inside the world, moving at the given speed', () => {
    const f = createFlock(200, 800, 600, seededRng(1), 90);
    expect(f.count).toBe(200);
    for (let i = 0; i < f.count; i++) {
      expect(f.x[i]).toBeGreaterThanOrEqual(0);
      expect(f.x[i]).toBeLessThan(800);
      expect(f.y[i]).toBeLessThan(600);
      expect(Math.hypot(f.vx[i], f.vy[i])).toBeCloseTo(90, 3);
    }
  });

  it('keeps existing birds when growing or shrinking', () => {
    const f = createFlock(10, 800, 600, seededRng(1));
    const bigger = resizeFlock(f, 15, 800, 600, seededRng(2));
    const smaller = resizeFlock(f, 4, 800, 600, seededRng(2));
    expect(bigger.count).toBe(15);
    expect(Array.from(bigger.x.subarray(0, 10))).toEqual(Array.from(f.x));
    expect(Array.from(smaller.vy)).toEqual(Array.from(f.vy.subarray(0, 4)));
    expect(resizeFlock(f, 10, 800, 600, seededRng(2))).toBe(f);
    expect(f.count).toBe(10);
  });
});

describe('nearest', () => {
  it('agrees with a brute-force search', () => {
    const f = createFlock(300, 800, 600, seededRng(7));
    const grid = buildGrid(f, 70, 800, 600);
    const idx = new Int32Array(7);
    const d2 = new Float32Array(7);
    for (const i of [0, 17, 123, 299]) {
      const n = nearest(grid, f, i, 7, 70, idx, d2);
      const brute = Array.from({ length: f.count }, (_, j) => j)
        .filter((j) => j !== i)
        .map((j) => ({ j, d: (f.x[j] - f.x[i]) ** 2 + (f.y[j] - f.y[i]) ** 2 }))
        .filter((e) => e.d <= 70 * 70)
        .sort((a, b) => a.d - b.d)
        .slice(0, 7);
      expect(n).toBe(brute.length);
      expect(Array.from(d2.subarray(0, n))).toEqual(brute.map((e) => Math.fround(e.d)));
    }
  });

  it('finds nothing for a lone bird and copes with birds outside the world', () => {
    const f = flockOf([[-50, -50, 1, 0], [900, 700, 1, 0]]);
    const grid = buildGrid(f, 70, 800, 600);
    expect(nearest(grid, f, 0, 7, 70, new Int32Array(7), new Float32Array(7))).toBe(0);
  });
});

describe('stepFlock', () => {
  it('returns a new flock and leaves the input untouched', () => {
    const f = createFlock(50, 800, 600, seededRng(3));
    const before = { x: Array.from(f.x), vx: Array.from(f.vx) };
    const next = stepFlock(f, DEFAULT_PARAMS, WORLD, 1 / 60, seededRng(4));
    expect(next).not.toBe(f);
    expect(next.x).not.toBe(f.x);
    expect(Array.from(f.x)).toEqual(before.x);
    expect(Array.from(f.vx)).toEqual(before.vx);
  });

  it('is deterministic for a given seed', () => {
    const f = createFlock(80, 800, 600, seededRng(3));
    expect(Array.from(run(f, DEFAULT_PARAMS, WORLD, 30, 9).x)).toEqual(Array.from(run(f, DEFAULT_PARAMS, WORLD, 30, 9).x));
  });

  it('can reuse a spare buffer but refuses to write over its input', () => {
    const f = createFlock(20, 800, 600, seededRng(3));
    const spare = allocFlock(20);
    expect(stepFlock(f, DEFAULT_PARAMS, WORLD, 1 / 60, seededRng(1), spare)).toBe(spare);
    expect(() => stepFlock(f, DEFAULT_PARAMS, WORLD, 1 / 60, seededRng(1), f)).toThrow();
    expect(() => stepFlock(f, DEFAULT_PARAMS, WORLD, 1 / 60, seededRng(1), allocFlock(3))).toThrow();
  });

  it('keeps every bird between the minimum and maximum speed', () => {
    const end = run(createFlock(150, 800, 600, seededRng(5)), DEFAULT_PARAMS, { ...WORLD, roost: { x: 400, y: 300 } }, 120);
    for (let i = 0; i < end.count; i++) {
      const speed = Math.hypot(end.vx[i], end.vy[i]);
      expect(speed).toBeGreaterThanOrEqual(DEFAULT_PARAMS.minSpeed - 0.01);
      expect(speed).toBeLessThanOrEqual(DEFAULT_PARAMS.maxSpeed + 0.01);
    }
  });

  it('clamps the time step so a long pause cannot fling birds away', () => {
    const f = flockOf([[400, 300, 100, 0]]);
    const next = stepFlock(f, ONLY({}), WORLD, 5, seededRng(1));
    expect(next.x[0] - 400).toBeCloseTo(100 * MAX_DT, 3);
  });

  it('separation pushes two close birds apart', () => {
    const f = flockOf([[400, 300, 60, 0], [406, 300, 60, 0]]);
    const end = run(f, ONLY({ separation: 2 }), WORLD, 20);
    expect(Math.hypot(end.x[1] - end.x[0], end.y[1] - end.y[0])).toBeGreaterThan(6);
  });

  it('cohesion pulls birds together', () => {
    const f = flockOf([[380, 300, 0, 60], [420, 300, 0, 60], [400, 340, 0, 60]]);
    const end = run(f, ONLY({ cohesion: 2 }), WORLD, 40);
    expect(spread(end)).toBeLessThan(spread(f));
  });

  it('alignment makes headings agree', () => {
    const f = createFlock(40, 200, 200, seededRng(11));
    const end = run(f, ONLY({ alignment: 2, perception: 300 }), { width: 200, height: 200 }, 400);
    expect(polarization(f)).toBeLessThan(0.5);
    expect(polarization(end)).toBeGreaterThan(0.8);
  });

  it('birds flee from a threat', () => {
    const threat = { x: 400, y: 300 };
    const f = flockOf([[410, 300, -60, 0], [400, 300, 60, 0]]);
    const end = run(f, ONLY({}), { ...WORLD, threats: [threat] }, 45);
    expect(Math.hypot(end.x[0] - threat.x, end.y[0] - threat.y)).toBeGreaterThan(40);
    expect(Math.hypot(end.x[1] - threat.x, end.y[1] - threat.y)).toBeGreaterThan(40);
  });

  it('a bird with a target flies to it and settles there', () => {
    const f = flockOf([[100, 100, 60, 0]]);
    const end = run(f, ONLY({}), { ...WORLD, targets: new Float32Array([500, 400]) }, 600);
    expect(Math.hypot(end.x[0] - 500, end.y[0] - 400)).toBeLessThan(4);
    expect(Math.hypot(end.vx[0], end.vy[0])).toBeLessThan(DEFAULT_PARAMS.minSpeed);
  });

  it('ignores NaN targets and target lists of the wrong length', () => {
    const f = flockOf([[100, 100, 60, 0], [300, 300, 60, 0]]);
    const free = run(f, ONLY({}), WORLD, 10);
    expect(Array.from(run(f, ONLY({}), { ...WORLD, targets: new Float32Array([NaN, NaN, NaN, NaN]) }, 10).x)).toEqual(Array.from(free.x));
    expect(Array.from(run(f, ONLY({}), { ...WORLD, targets: new Float32Array([5, 5]) }, 10).x)).toEqual(Array.from(free.x));
  });

  it('the roost and the soft edges keep the flock on screen', () => {
    const world = { ...WORLD, roost: { x: 400, y: 300 } };
    const end = run(createFlock(120, 800, 600, seededRng(8)), DEFAULT_PARAMS, world, 900);
    const c = centroid(end);
    expect(Math.hypot(c.x - 400, c.y - 300)).toBeLessThan(200);
    let outside = 0;
    for (let i = 0; i < end.count; i++) {
      if (end.x[i] < -40 || end.x[i] > 840 || end.y[i] < -40 || end.y[i] > 640) outside++;
    }
    expect(outside).toBe(0);
  });

  it('a default flock organises itself: order emerges from local rules', () => {
    const rng = seededRng(5);
    const start = createFlock(200, 1200, 700, seededRng(21));
    let state = start;
    for (let s = 0; s < 60 * 25; s++) {
      const roost = wanderingRoost(s / 60, 1200, 700);
      state = stepFlock(state, DEFAULT_PARAMS, { width: 1200, height: 700, roost }, 1 / 60, rng);
    }
    expect(polarization(start)).toBeLessThan(0.3);
    expect(polarization(state)).toBeGreaterThan(0.7);
    expect(spread(state)).toBeLessThan(spread(start));
  });
});

describe('wanderingRoost', () => {
  it('stays well inside the screen and keeps moving', () => {
    const points = Array.from({ length: 200 }, (_, i) => wanderingRoost(i, 1000, 600));
    for (const p of points) {
      expect(p.x).toBeGreaterThan(150);
      expect(p.x).toBeLessThan(850);
      expect(p.y).toBeGreaterThan(100);
      expect(p.y).toBeLessThan(500);
    }
    expect(points[0]).not.toEqual(points[5]);
  });
});

describe('stats', () => {
  it('polarization is 1 for aligned birds, 0 for opposed or stationary ones', () => {
    expect(polarization(flockOf([[0, 0, 5, 0], [9, 9, 50, 0]]))).toBeCloseTo(1);
    expect(polarization(flockOf([[0, 0, 5, 0], [9, 9, -5, 0]]))).toBeCloseTo(0);
    expect(polarization(flockOf([[0, 0, 0, 0]]))).toBe(0);
    expect(polarization(allocFlock(0))).toBe(0);
  });

  it('centroid and spread describe where the flock is', () => {
    const f = flockOf([[0, 0, 1, 0], [10, 0, 1, 0]]);
    expect(centroid(f)).toEqual({ x: 5, y: 0 });
    expect(spread(f)).toBe(5);
    expect(centroid(allocFlock(0))).toEqual({ x: 0, y: 0 });
    expect(spread(allocFlock(0))).toBe(0);
  });
});

describe('withParam', () => {
  it('returns new params, clamped to the allowed range', () => {
    const next = withParam(DEFAULT_PARAMS, 'neighbors', 99);
    expect(next).not.toBe(DEFAULT_PARAMS);
    expect(next.neighbors).toBe(12);
    expect(DEFAULT_PARAMS.neighbors).toBe(7);
    expect(withParam(DEFAULT_PARAMS, 'cohesion', -4).cohesion).toBe(0);
    expect(withParam(DEFAULT_PARAMS, 'cohesion', NaN)).toBe(DEFAULT_PARAMS);
  });
});

describe('shapes', () => {
  it('pairs birds with points left to right', () => {
    const f = flockOf([[300, 0, 1, 0], [100, 0, 1, 0], [200, 0, 1, 0]]);
    const targets = assignTargets(f, new Float32Array([30, 1, 10, 1, 20, 1]));
    expect(Array.from(targets)).toEqual([30, 1, 10, 1, 20, 1]);
  });

  it('shares points when there are more birds than points', () => {
    const f = flockOf([[1, 0, 1, 0], [2, 0, 1, 0], [3, 0, 1, 0], [4, 0, 1, 0]]);
    expect(Array.from(assignTargets(f, new Float32Array([10, 0, 20, 0])))).toEqual([10, 0, 10, 0, 20, 0, 20, 0]);
  });

  it('can leave part of the flock free', () => {
    const f = createFlock(100, 800, 600, seededRng(2));
    const targets = assignTargets(f, new Float32Array([1, 1, 2, 2, 3, 3]), 0.25);
    const assigned = Array.from({ length: 100 }, (_, i) => !Number.isNaN(targets[i * 2])).filter(Boolean).length;
    expect(assigned).toBe(25);
  });

  it('gives everyone NaN when there is nothing to form', () => {
    const f = flockOf([[1, 0, 1, 0]]);
    expect(Number.isNaN(assignTargets(f, new Float32Array(0))[0])).toBe(true);
    expect(Number.isNaN(assignTargets(f, new Float32Array([5, 5]), 0)[0])).toBe(true);
  });

  it('pickPoints thins a point list evenly', () => {
    const candidates = new Float32Array([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(Array.from(pickPoints(candidates, 2))).toEqual([0, 0, 2, 2]);
    expect(pickPoints(candidates, 99).length).toBe(8);
    expect(pickPoints(new Float32Array(0), 5).length).toBe(0);
    expect(pickPoints(candidates, 0).length).toBe(0);
  });
});
