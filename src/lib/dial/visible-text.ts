// The text a reader can see, as one normalized string, with a map back to where
// each character came from. The page walks its DOM into tokens (a text node, or a
// break between blocks); this module does the rest and knows nothing about the DOM.
//
// Normalizing: runs of whitespace become one space, blocks are separated by one
// newline, and there is no whitespace at the start or end of a line.

export type TextToken = { readonly kind: 'text'; readonly value: string } | { readonly kind: 'break' };

export interface VisibleText {
  readonly text: string;
  /** For each character of `text`: the index of the token it came from, or -1 for a line break. */
  readonly tokenOf: readonly number[];
  /** For each character of `text`: its offset inside that token's value (-1 for a line break). */
  readonly offsetOf: readonly number[];
}

/** A stretch of one source token: `value.slice(from, to)`. */
export interface TokenSlice {
  readonly token: number;
  readonly from: number;
  readonly to: number;
}

type Gap = { readonly kind: 'none' } | { readonly kind: 'line' } | { readonly kind: 'space'; readonly token: number; readonly offset: number };

const NO_SOURCE = -1;
const WHITESPACE = /\s/;
const NO_GAP: Gap = { kind: 'none' };
const LINE_GAP: Gap = { kind: 'line' };

export function buildVisibleText(tokens: readonly TextToken[]): VisibleText {
  const chars: string[] = [];
  const tokenOf: number[] = [];
  const offsetOf: number[] = [];
  let gap: Gap = NO_GAP;
  const push = (char: string, token: number, offset: number): void => {
    chars.push(char);
    tokenOf.push(token);
    offsetOf.push(offset);
  };
  // Whitespace is only written once more text follows it, so lines never start or end with it.
  const writeGap = (): void => {
    if (chars.length > 0 && gap.kind === 'line') push('\n', NO_SOURCE, NO_SOURCE);
    if (chars.length > 0 && gap.kind === 'space') push(' ', gap.token, gap.offset);
    gap = NO_GAP;
  };
  tokens.forEach((token, index) => {
    if (token.kind === 'break') {
      gap = LINE_GAP;
      return;
    }
    for (let offset = 0; offset < token.value.length; offset += 1) {
      const char = token.value[offset];
      if (!WHITESPACE.test(char)) {
        writeGap();
        push(char, index, offset);
      } else if (gap.kind === 'none') {
        gap = { kind: 'space', token: index, offset };
      }
    }
  });
  return { text: chars.join(''), tokenOf, offsetOf };
}

/** The source stretches behind `text.slice(start, end)`, one per token, in order. */
export function slicesFor(visible: VisibleText, start: number, end: number): TokenSlice[] {
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end > visible.text.length) {
    throw new RangeError(`slicesFor: ${start}–${end} is outside the text (0–${visible.text.length})`);
  }
  const slices: TokenSlice[] = [];
  for (let i = start; i < end; i += 1) {
    const token = visible.tokenOf[i];
    if (token === NO_SOURCE) continue;
    const to = visible.offsetOf[i] + 1;
    const last = slices.at(-1);
    if (last && last.token === token) slices[slices.length - 1] = { ...last, to };
    else slices.push({ token, from: to - 1, to });
  }
  return slices;
}

/**
 * The index in `text` of the character at `offset` inside source token `token`
 * (or the nearest one before it, inside collapsed whitespace); null if there is none.
 */
export function indexOfSource(visible: VisibleText, token: number, offset: number): number | null {
  let found: number | null = null;
  for (let i = 0; i < visible.tokenOf.length; i += 1) {
    const source = visible.tokenOf[i];
    // Tokens appear in order, so once past this one there is nothing more to find.
    if (source > token) break;
    if (source === token && visible.offsetOf[i] <= offset) found = i;
  }
  return found;
}
