import { describe, expect, it } from 'vitest';
import { DEFAULT_PARAMS } from '../flock/params';
import { seededRng } from '../flock/rng';
import { createFlock, stepFlock } from '../flock/step';
import type { Flock } from '../flock/types';
import {
  BYTES_PER_BIRD,
  MAX_BIRDS,
  MIN_BIRDS,
  STRIP_PARAMS,
  TUNE_BIRDS,
  birdsForArea,
  clampBirds,
  describeFlockState,
  flockBytes,
  gatherAt,
  isTunable,
  rescaleFlock,
  stripParams,
} from './flock-state';
import { gzipSize } from './gzip';
import { compressionStats } from './stats';

function tinyFlock(): Flock {
  return {
    count: 2,
    x: new Float32Array([1, 2]),
    y: new Float32Array([3, 4]),
    vx: new Float32Array([5, 6]),
    vy: new Float32Array([7, 8]),
  };
}

describe('flockBytes', () => {
  it('stores four 32-bit floats per bird', () => {
    expect(BYTES_PER_BIRD).toBe(16);
    expect(flockBytes(tinyFlock()).length).toBe(2 * BYTES_PER_BIRD);
  });

  it('keeps every value: x, then y, then vx, then vy', () => {
    const values = new Float32Array(flockBytes(tinyFlock()).buffer);
    expect([...values]).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it('only takes the birds that are counted, not spare room in the buffers', () => {
    const roomy: Flock = { ...tinyFlock(), count: 1 };
    expect([...new Float32Array(flockBytes(roomy).buffer)]).toEqual([1, 3, 5, 7]);
  });

  it('does not share memory with the flock', () => {
    const flock = tinyFlock();
    const bytes = flockBytes(flock);
    flock.x[0] = 99;
    expect(new Float32Array(bytes.buffer)[0]).toBe(1);
  });

  it('is empty for an empty flock', () => {
    const none: Flock = { count: 0, x: new Float32Array(0), y: new Float32Array(0), vx: new Float32Array(0), vy: new Float32Array(0) };
    expect(flockBytes(none).length).toBe(0);
  });
});

describe('a flying flock', () => {
  it('hardly gets smaller when gzipped', async () => {
    const rng = seededRng(7);
    const world = { width: 640, height: 120 };
    let flock = createFlock(120, world.width, world.height, rng);
    for (let step = 0; step < 200; step += 1) flock = stepFlock(flock, DEFAULT_PARAMS, world, 1 / 30, rng);
    const bytes = flockBytes(flock);
    const ratio = (await gzipSize(bytes)) / bytes.length;
    expect(ratio).toBeGreaterThan(0.85);
  });
});

describe('birdsForArea', () => {
  it('grows with the space the flock has', () => {
    expect(birdsForArea(640, 120)).toBeGreaterThan(birdsForArea(480, 120));
  });

  it('never goes below the smallest or above the largest flock', () => {
    expect(birdsForArea(10, 10)).toBe(MIN_BIRDS);
    expect(birdsForArea(5000, 5000)).toBe(MAX_BIRDS);
  });

  it('gives the smallest flock for a space that cannot be measured', () => {
    expect(birdsForArea(Number.NaN, 120)).toBe(MIN_BIRDS);
    expect(birdsForArea(-3, 120)).toBe(MIN_BIRDS);
  });

  it('returns a whole number', () => {
    expect(Number.isInteger(birdsForArea(333, 97))).toBe(true);
  });
});

describe('gatherAt', () => {
  it('sends every bird to the same point, as x and y pairs', () => {
    expect([...gatherAt(3, { x: 10, y: 20 })]).toEqual([10, 20, 10, 20, 10, 20]);
  });

  it('is empty for no birds', () => {
    expect(gatherAt(0, { x: 1, y: 1 }).length).toBe(0);
  });

  it('rejects a count that is not a whole number of birds', () => {
    expect(() => gatherAt(-1, { x: 0, y: 0 })).toThrow(RangeError);
    expect(() => gatherAt(1.5, { x: 0, y: 0 })).toThrow(RangeError);
  });
});

describe('describeFlockState', () => {
  it('says how many birds, how big their state is and what gzip made of it', () => {
    expect(describeFlockState(96, compressionStats(1536, 1460))).toBe('96 starlings · 1,536 B → 1,460 B gzipped (saves 5%)');
  });

  it('says so when gzip made it bigger', () => {
    expect(describeFlockState(2, compressionStats(32, 52))).toBe('2 starlings · 32 B → 52 B gzipped (adds 20 B)');
  });

  it('uses the singular for one bird', () => {
    expect(describeFlockState(1, compressionStats(16, 16))).toBe('1 starling · 16 B → 16 B gzipped (breaks even)');
  });
});

describe('stripParams', () => {
  it('gives the strip its own flock when nothing has been tuned', () => {
    const untuned = stripParams(DEFAULT_PARAMS);
    expect(untuned.maxSpeed).toBeCloseTo(STRIP_PARAMS.maxSpeed);
    expect({ ...untuned, maxSpeed: STRIP_PARAMS.maxSpeed }).toEqual(STRIP_PARAMS);
  });

  it('carries the tuned rule weights and neighbour count over as they are', () => {
    const tuned = stripParams({ ...DEFAULT_PARAMS, separation: 2.5, alignment: 0, cohesion: 3, neighbors: 12 });
    expect(tuned).toMatchObject({ separation: 2.5, alignment: 0, cohesion: 3, neighbors: 12 });
  });

  it('scales the tuned speed to the strip', () => {
    const doubled = stripParams({ ...DEFAULT_PARAMS, maxSpeed: DEFAULT_PARAMS.maxSpeed * 2 });
    expect(doubled.maxSpeed).toBeCloseTo(STRIP_PARAMS.maxSpeed * 2);
  });

  it('never lets the top speed fall below the slowest a bird may fly', () => {
    expect(stripParams({ ...DEFAULT_PARAMS, maxSpeed: 1 }).maxSpeed).toBe(STRIP_PARAMS.minSpeed);
  });

  it('keeps everything that is not tunable at the strip’s own scale', () => {
    const tuned = stripParams({ ...DEFAULT_PARAMS, perception: 999, margin: 999, fleeRadius: 999 });
    expect(tuned).toMatchObject({ perception: STRIP_PARAMS.perception, margin: STRIP_PARAMS.margin, fleeRadius: STRIP_PARAMS.fleeRadius });
  });
});

describe('clampBirds', () => {
  it('keeps a number of birds inside what the strip allows', () => {
    expect(clampBirds(TUNE_BIRDS.min - 5)).toBe(TUNE_BIRDS.min);
    expect(clampBirds(TUNE_BIRDS.max + 5)).toBe(TUNE_BIRDS.max);
    expect(clampBirds(80)).toBe(80);
  });

  it('rounds to a whole bird', () => {
    expect(clampBirds(80.6)).toBe(81);
  });

  it('falls back to the smallest flock for something that is not a number', () => {
    expect(clampBirds(Number.NaN)).toBe(TUNE_BIRDS.min);
  });

  it('allows every flock the page picks by itself', () => {
    expect(TUNE_BIRDS.min).toBeLessThanOrEqual(MIN_BIRDS);
    expect(TUNE_BIRDS.max).toBeGreaterThanOrEqual(MAX_BIRDS);
  });
});

describe('isTunable', () => {
  it('knows the rules a visitor may tune', () => {
    expect(['separation', 'alignment', 'cohesion', 'neighbors', 'maxSpeed'].every(isTunable)).toBe(true);
  });

  it('refuses anything else', () => {
    expect(isTunable('perception')).toBe(false);
    expect(isTunable('toString')).toBe(false);
    expect(isTunable(undefined)).toBe(false);
  });
});

describe('rescaleFlock', () => {
  const from = { width: 600, height: 120 };

  it('moves every bird to the same place in a sky of another size', () => {
    const flock: Flock = { ...tinyFlock(), x: new Float32Array([150, 600]), y: new Float32Array([30, 120]) };
    const moved = rescaleFlock(flock, from, { width: 300, height: 60 });
    expect([...moved.x]).toEqual([75, 300]);
    expect([...moved.y]).toEqual([15, 60]);
  });

  it('keeps the birds flying as they were', () => {
    const flock = tinyFlock();
    const moved = rescaleFlock(flock, from, { width: 300, height: 60 });
    expect([...moved.vx]).toEqual([...flock.vx]);
    expect([...moved.vy]).toEqual([...flock.vy]);
    expect(moved.count).toBe(flock.count);
  });

  it('does not change the flock it was given', () => {
    const flock = tinyFlock();
    const moved = rescaleFlock(flock, from, { width: 300, height: 60 });
    expect([...flock.x]).toEqual([1, 2]);
    expect(moved.x).not.toBe(flock.x);
    expect(moved.vx).not.toBe(flock.vx);
  });

  it('returns the same flock when the sky is the same size', () => {
    const flock = tinyFlock();
    expect(rescaleFlock(flock, from, { ...from })).toBe(flock);
  });

  it('refuses a sky without a size', () => {
    expect(() => rescaleFlock(tinyFlock(), { width: 0, height: 120 }, from)).toThrow(RangeError);
    expect(() => rescaleFlock(tinyFlock(), from, { width: 300, height: Number.NaN })).toThrow(RangeError);
  });
});
