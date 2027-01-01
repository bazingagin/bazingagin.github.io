// The grain: a small square tile of noise that is repeated over a region while it is unresolved.
// Every pixel's strength is |N(0, 1)|, painted in ink or (for a share of pixels) the expert's colour.
import { gaussian, seededRng } from './rng';

export interface Rgb {
  readonly r: number;
  readonly g: number;
  readonly b: number;
}

export interface GrainOptions {
  /** Width and height of the tile in pixels. */
  readonly size: number;
  readonly seed: number;
  readonly ink: Rgb;
  readonly accent: Rgb;
  /** 0..1: share of pixels painted in the accent colour. */
  readonly accentShare?: number;
}

export const MAX_TILE_SIZE = 256;
const DEFAULT_ACCENT_SHARE = 0.22;
/** Scales |N(0, 1)| to an opacity; above 1 is clipped. */
const ALPHA_GAIN = 0.62;
const CHANNELS = 4;
const CHANNEL_MAX = 255;
const HEX_PATTERN = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i;
const RGB_PATTERN = /^rgba?\(\s*(\d{1,3})[\s,]+(\d{1,3})[\s,]+(\d{1,3})(?:[\s,/]+[\d.]+%?)?\s*\)$/i;

function fromHex(digits: string): Rgb {
  const full = digits.length === 3 ? [...digits].map((d) => d + d).join('') : digits;
  const value = Number.parseInt(full, 16);
  return { r: (value >> 16) & CHANNEL_MAX, g: (value >> 8) & CHANNEL_MAX, b: value & CHANNEL_MAX };
}

/** Parse "#rgb", "#rrggbb" or "rgb(r, g, b)". Returns null for anything else. */
export function parseColor(text: string): Rgb | null {
  const source = text.trim();
  const hex = HEX_PATTERN.exec(source);
  if (hex) return fromHex(hex[1]);
  const rgb = RGB_PATTERN.exec(source);
  if (!rgb) return null;
  const [r, g, b] = [rgb[1], rgb[2], rgb[3]].map(Number);
  return [r, g, b].every((channel) => channel <= CHANNEL_MAX) ? { r, g, b } : null;
}

function assertOptions(size: number, accentShare: number): void {
  if (!Number.isInteger(size) || size < 1 || size > MAX_TILE_SIZE) {
    throw new RangeError(`denoise: tile size must be a whole number from 1 to ${MAX_TILE_SIZE}, got ${size}`);
  }
  if (!(accentShare >= 0 && accentShare <= 1)) {
    throw new RangeError(`denoise: accent share must be between 0 and 1, got ${accentShare}`);
  }
}

/** RGBA pixels (row by row) for a size x size grain tile. The same options always give the same tile. */
export function makeGrain(options: GrainOptions): Uint8ClampedArray {
  const { size, seed, ink, accent, accentShare = DEFAULT_ACCENT_SHARE } = options;
  assertOptions(size, accentShare);
  const rng = seededRng(seed);
  const data = new Uint8ClampedArray(size * size * CHANNELS);
  for (let offset = 0; offset < data.length; offset += CHANNELS) {
    const strength = Math.min(1, Math.abs(gaussian(rng)) * ALPHA_GAIN);
    const colour = rng() < accentShare ? accent : ink;
    data.set([colour.r, colour.g, colour.b, Math.round(strength * CHANNEL_MAX)], offset);
  }
  return data;
}
