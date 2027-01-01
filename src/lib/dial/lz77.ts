// What a compressor like gzip sees as repetition. gzip's first stage (LZ77) replaces
// a stretch of text it has seen before with a pointer: "copy `length` characters from
// `distance` back". This finds those pointers so the page can show them.
//
// It is an illustration, not zlib: matching is greedy and works on characters, where
// gzip works on bytes and looks one step ahead, so real gzip picks slightly different
// repeats. The limits (3–258 long, at most 32,768 back) are DEFLATE's own (RFC 1951).

export interface Repeat {
  /** Where the repeated stretch starts in the text. */
  readonly start: number;
  readonly length: number;
  /** How far back its earlier copy starts. */
  readonly distance: number;
}

export interface Lz77Options {
  readonly minLength?: number;
  readonly maxLength?: number;
  /** How far back a repeat may point. */
  readonly window?: number;
  /** How many earlier candidates to try per position (newest first). */
  readonly maxChain?: number;
}

export type RepeatSize = 'short' | 'medium' | 'long';

export const DEFLATE_LIMITS = { minLength: 3, maxLength: 258, window: 32768, maxChain: 64 } as const;

const MEDIUM_FROM = 8;
const LONG_FROM = 20;

type Limits = Required<Lz77Options>;
/** Earlier positions of each `minLength`-character stretch, oldest first. */
type Seen = Map<string, number[]>;

function resolveLimits(options: Lz77Options): Limits {
  const limits = { ...DEFLATE_LIMITS, ...options };
  const whole = Object.values(limits).every((value) => Number.isInteger(value) && value >= 1);
  if (!whole) throw new RangeError('findRepeats: every limit must be a whole number of at least 1');
  if (limits.maxLength < limits.minLength) throw new RangeError('findRepeats: maxLength is below minLength');
  return limits;
}

function matchLength(text: string, earlier: number, position: number, max: number): number {
  let length = 0;
  while (length < max && text.charCodeAt(earlier + length) === text.charCodeAt(position + length)) length += 1;
  return length;
}

function longestMatch(text: string, position: number, seen: Seen, limits: Limits): Repeat | null {
  const earlier = seen.get(text.slice(position, position + limits.minLength));
  if (!earlier) return null;
  const max = Math.min(limits.maxLength, text.length - position);
  const oldest = Math.max(0, earlier.length - limits.maxChain);
  let best: Repeat | null = null;
  for (let i = earlier.length - 1; i >= oldest; i -= 1) {
    const distance = position - earlier[i];
    if (distance > limits.window) break;
    const length = matchLength(text, earlier[i], position, max);
    // Strictly longer only: of equally long matches the nearest wins.
    if (!best || length > best.length) best = { start: position, length, distance };
    if (length === max) break;
  }
  return best;
}

/** Note the positions `from … from + count - 1` so later text can point back at them. */
function remember(text: string, from: number, count: number, seen: Seen, keyLength: number): void {
  for (let position = from; position < from + count && position + keyLength <= text.length; position += 1) {
    const key = text.slice(position, position + keyLength);
    const earlier = seen.get(key);
    if (earlier) earlier.push(position);
    else seen.set(key, [position]);
  }
}

/** Every stretch of `text` that repeats something earlier, in order and never overlapping. */
export function findRepeats(text: string, options: Lz77Options = {}): Repeat[] {
  const limits = resolveLimits(options);
  const seen: Seen = new Map();
  const repeats: Repeat[] = [];
  let position = 0;
  while (position < text.length) {
    const match = longestMatch(text, position, seen, limits);
    const step = match ? match.length : 1;
    if (match) repeats.push(match);
    remember(text, position, step, seen, limits.minLength);
    position += step;
  }
  return repeats;
}

/**
 * Rebuild the text the way a decompressor would: characters outside the repeats are
 * read from `text`, everything inside a repeat is copied from what has been rebuilt
 * so far. Getting `text` back proves the repeats are real.
 */
export function replay(text: string, repeats: readonly Repeat[]): string {
  const out: string[] = [];
  const copyLiterals = (until: number): void => {
    for (let i = out.length; i < until; i += 1) out.push(text[i]);
  };
  for (const repeat of repeats) {
    if (repeat.start < out.length || repeat.start + repeat.length > text.length) {
      throw new RangeError(`replay: the repeat at ${repeat.start} overlaps another or runs past the end`);
    }
    if (repeat.distance < 1 || repeat.distance > repeat.start) {
      throw new RangeError(`replay: the repeat at ${repeat.start} points before the start of the text`);
    }
    copyLiterals(repeat.start);
    // One at a time: a repeat may overlap its own source ("abcabcabc").
    for (let k = 0; k < repeat.length; k += 1) out.push(out[out.length - repeat.distance]);
  }
  copyLiterals(text.length);
  return out.join('');
}

/** How many characters are stored as pointers instead of literally. */
export function coveredLength(repeats: readonly Repeat[]): number {
  return repeats.reduce((sum, repeat) => sum + repeat.length, 0);
}

/** The repeat covering character `index`, or null if that character is a literal. */
export function repeatAt(repeats: readonly Repeat[], index: number): Repeat | null {
  let low = 0;
  let high = repeats.length - 1;
  while (low <= high) {
    const middle = (low + high) >> 1;
    const repeat = repeats[middle];
    if (index < repeat.start) high = middle - 1;
    else if (index >= repeat.start + repeat.length) low = middle + 1;
    else return repeat;
  }
  return null;
}

export function sizeClass(length: number): RepeatSize {
  if (length >= LONG_FROM) return 'long';
  return length >= MEDIUM_FROM ? 'medium' : 'short';
}
