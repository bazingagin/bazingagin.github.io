// Pair birds with points of a shape (e.g. pixels of a word) so the flock can
// settle into it. Pure maths; sampling the pixels lives in text-points.ts.
import type { Flock } from './types';

/**
 * Give each bird a target point. Birds and points are both ordered left to
 * right and paired off, so the flock sweeps into place without everyone
 * crossing paths. With fewer points than birds, points are shared evenly;
 * `fraction` (0–1) leaves the rest of the flock flying free.
 */
export function assignTargets(flock: Flock, points: Float32Array, fraction = 1): Float32Array {
  const targets = new Float32Array(flock.count * 2).fill(NaN);
  const pointCount = Math.floor(points.length / 2);
  const used = Math.min(flock.count, Math.max(0, Math.round(flock.count * fraction)));
  if (pointCount === 0 || used === 0) return targets;

  const birdOrder = Array.from({ length: flock.count }, (_, i) => i).sort((a, b) => flock.x[a] - flock.x[b]);
  const pointOrder = Array.from({ length: pointCount }, (_, i) => i).sort((a, b) => points[a * 2] - points[b * 2]);
  // Take every (count/used)-th bird so the free birds are spread through the flock.
  const stride = flock.count / used;
  for (let n = 0; n < used; n++) {
    const bird = birdOrder[Math.floor(n * stride)];
    const point = pointOrder[Math.floor((n / used) * pointCount)];
    targets[bird * 2] = points[point * 2];
    targets[bird * 2 + 1] = points[point * 2 + 1];
  }
  return targets;
}

/** Pick `count` points from a list of candidates, evenly spread through it. */
export function pickPoints(candidates: Float32Array, count: number): Float32Array {
  const available = Math.floor(candidates.length / 2);
  if (available === 0 || count <= 0) return new Float32Array(0);
  const take = Math.min(count, available);
  const out = new Float32Array(take * 2);
  for (let n = 0; n < take; n++) {
    const source = Math.floor((n / take) * available);
    out[n * 2] = candidates[source * 2];
    out[n * 2 + 1] = candidates[source * 2 + 1];
  }
  return out;
}
