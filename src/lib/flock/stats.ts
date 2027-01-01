import type { Flock, Point } from './types';

/**
 * Polarization (order parameter): length of the average heading, from 0
 * (everyone flying a different way) to 1 (perfectly aligned).
 */
export function polarization(flock: Flock): number {
  let sx = 0;
  let sy = 0;
  let moving = 0;
  for (let i = 0; i < flock.count; i++) {
    const speed = Math.hypot(flock.vx[i], flock.vy[i]);
    if (speed === 0) continue;
    sx += flock.vx[i] / speed;
    sy += flock.vy[i] / speed;
    moving++;
  }
  return moving === 0 ? 0 : Math.hypot(sx, sy) / moving;
}

export function centroid(flock: Flock): Point {
  if (flock.count === 0) return { x: 0, y: 0 };
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < flock.count; i++) {
    sx += flock.x[i];
    sy += flock.y[i];
  }
  return { x: sx / flock.count, y: sy / flock.count };
}

/** Average distance of the birds from their centroid (how spread out they are). */
export function spread(flock: Flock): number {
  if (flock.count === 0) return 0;
  const c = centroid(flock);
  let sum = 0;
  for (let i = 0; i < flock.count; i++) sum += Math.hypot(flock.x[i] - c.x, flock.y[i] - c.y);
  return sum / flock.count;
}
