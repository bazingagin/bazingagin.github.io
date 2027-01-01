// Uniform grid for neighbour lookups, so each bird only looks at nearby cells
// instead of the whole flock.
import type { Flock } from './types';

export interface Grid {
  readonly cell: number;
  readonly cols: number;
  readonly rows: number;
  /** First bird in each cell, or -1. */
  readonly head: Int32Array;
  /** Next bird in the same cell, or -1. */
  readonly next: Int32Array;
}

function clampIndex(value: number, size: number): number {
  return value < 0 ? 0 : value >= size ? size - 1 : value;
}

export function buildGrid(flock: Flock, cell: number, width: number, height: number): Grid {
  const cols = Math.max(1, Math.ceil(width / cell));
  const rows = Math.max(1, Math.ceil(height / cell));
  const head = new Int32Array(cols * rows).fill(-1);
  const next = new Int32Array(flock.count).fill(-1);
  for (let i = 0; i < flock.count; i++) {
    const cx = clampIndex(Math.floor(flock.x[i] / cell), cols);
    const cy = clampIndex(Math.floor(flock.y[i] / cell), rows);
    const slot = cy * cols + cx;
    next[i] = head[slot];
    head[slot] = i;
  }
  return { cell, cols, rows, head, next };
}

/**
 * Find up to `k` nearest neighbours of bird `i` within `radius`.
 * Writes indices (nearest first) into `outIndex` and squared distances into
 * `outDist2`; returns how many were found. The caller owns the buffers.
 */
export function nearest(
  grid: Grid,
  flock: Flock,
  i: number,
  k: number,
  radius: number,
  outIndex: Int32Array,
  outDist2: Float32Array,
): number {
  const px = flock.x[i];
  const py = flock.y[i];
  const r2 = radius * radius;
  const reach = Math.max(1, Math.ceil(radius / grid.cell));
  const cx = clampIndex(Math.floor(px / grid.cell), grid.cols);
  const cy = clampIndex(Math.floor(py / grid.cell), grid.rows);
  let found = 0;

  for (let gy = Math.max(0, cy - reach); gy <= Math.min(grid.rows - 1, cy + reach); gy++) {
    for (let gx = Math.max(0, cx - reach); gx <= Math.min(grid.cols - 1, cx + reach); gx++) {
      for (let j = grid.head[gy * grid.cols + gx]; j !== -1; j = grid.next[j]) {
        if (j === i) continue;
        const dx = flock.x[j] - px;
        const dy = flock.y[j] - py;
        const d2 = dx * dx + dy * dy;
        if (d2 > r2 || (found === k && d2 >= outDist2[k - 1])) continue;
        // Insertion sort into the k best so far.
        let slot = found < k ? found++ : k - 1;
        while (slot > 0 && outDist2[slot - 1] > d2) {
          outDist2[slot] = outDist2[slot - 1];
          outIndex[slot] = outIndex[slot - 1];
          slot--;
        }
        outDist2[slot] = d2;
        outIndex[slot] = j;
      }
    }
  }
  return found;
}
