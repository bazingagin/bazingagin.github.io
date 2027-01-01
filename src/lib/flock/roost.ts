import type { Point } from './types';

const PERIOD_X = 38; // seconds for one sweep left-right-left
const PERIOD_Y = 23;

/**
 * Where the flock is drawn to at time `t` (seconds): a slow figure that wanders
 * around the middle of the screen. Chasing it is what makes the flock sweep
 * back and forth instead of circling one spot.
 */
export function wanderingRoost(t: number, width: number, height: number): Point {
  return {
    x: width / 2 + 0.3 * width * Math.cos((2 * Math.PI * t) / PERIOD_X),
    y: height / 2 + 0.26 * height * Math.sin((2 * Math.PI * t) / PERIOD_Y),
  };
}
