// Wing-beat timing: how far open a bird's wings are at a given moment.
// Starlings fly in short bursts of quick beats with a brief glide in between,
// and no two birds are in step, so each bird gets its own offset and tempo.

/** Wing beats per second for an average bird (slowed from life so it reads on screen). */
export const FLAP_HZ = 4.2;
/** Beats in one burst before the bird glides. */
export const BEATS_PER_CYCLE = 5;
/** Share of each cycle spent gliding with the wings held open. */
export const GLIDE_SHARE = 0.3;
/** Slowest and fastest tempo, as a multiple of FLAP_HZ. */
const TEMPO_MIN = 0.88;
const TEMPO_RANGE = 0.24;

// Multiplying an index by an irrational number and keeping the fraction gives
// values that are evenly scattered and never repeat (a low-discrepancy sequence).
const GOLDEN = 0.618033988749895;
const PLASTIC = 0.754877666246693;

function frac(value: number): number {
  return value - Math.floor(value);
}

/** A bird's fixed place in the cycle, in [0, 1). */
export function birdPhase(index: number): number {
  return frac(index * GOLDEN);
}

/** Length of one flap-and-glide cycle for this bird, in seconds. */
export function cycleSeconds(index: number): number {
  const tempo = TEMPO_MIN + TEMPO_RANGE * frac(index * PLASTIC);
  return BEATS_PER_CYCLE / (FLAP_HZ * tempo) / (1 - GLIDE_SHARE);
}

/** Wing opening from 0 (folded, mid-beat) to 1 (fully open) for bird `index` at `time` seconds. */
export function wingSpread(time: number, index: number): number {
  if (!Number.isFinite(time)) return 1;
  const cycle = frac(time / cycleSeconds(index) + birdPhase(index));
  const flapping = 1 - GLIDE_SHARE;
  if (cycle >= flapping) return 1;
  const beat = (cycle / flapping) * BEATS_PER_CYCLE;
  return 0.5 + 0.5 * Math.cos(beat * 2 * Math.PI);
}
