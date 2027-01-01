// Seeded randomness, so a seed fully decides how the page is sampled (and tests are repeatable).

export type Rng = () => number;

const UINT32_RANGE = 4294967296;
/** Smallest uniform value fed to the logarithm in Box-Muller (log(0) is -Infinity). */
const MIN_UNIFORM = 1e-12;
// Numerical Recipes linear congruential constants: full period, so a seed never maps to itself.
const LCG_MULTIPLIER = 1664525;
const LCG_INCREMENT = 1013904223;
const SEED_LABEL_MASK = 0xffff;
const SEED_LABEL_DIGITS = 4;
const HEX = 16;

/** mulberry32: small, fast, good enough for visual noise. Returns values in [0, 1). */
export function seededRng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / UINT32_RANGE;
  };
}

/** One sample from N(0, 1) (Box-Muller). */
export function gaussian(rng: Rng): number {
  const radius = Math.sqrt(-2 * Math.log(Math.max(rng(), MIN_UNIFORM)));
  return radius * Math.cos(2 * Math.PI * rng());
}

/** Fisher-Yates on a copy; the input is left alone. */
export function shuffled<T>(items: readonly T[], rng: Rng): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

/** The seed for the next sample; always different from the one given. */
export function nextSeed(seed: number): number {
  return (Math.imul(seed >>> 0, LCG_MULTIPLIER) + LCG_INCREMENT) >>> 0;
}

/** Short label for the interface: the low 16 bits as four hex digits. */
export function formatSeed(seed: number): string {
  return ((seed >>> 0) & SEED_LABEL_MASK).toString(HEX).padStart(SEED_LABEL_DIGITS, '0');
}
