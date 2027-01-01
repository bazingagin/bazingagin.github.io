// The detents of the compression dial: 0 is the most compressed (one line),
// the last is lossless (everything). Each block on the page lists the levels it
// is shown at in a `data-l` attribute; the page's current level sits on <html>.

export interface DialLevel {
  /** URL hash for this setting, e.g. "/#summary". */
  readonly id: string;
  readonly label: string;
  /** Short form of the label, for the marks under the dial. */
  readonly tick: string;
  /** What survives at this setting, in a few words. */
  readonly keeps: string;
}

export const LEVELS: readonly DialLevel[] = [
  { id: 'line', label: 'one line', tick: 'line', keeps: 'the whole site in one line' },
  { id: 'tldr', label: 'tl;dr', tick: 'tl;dr', keeps: 'one sentence and the counts' },
  { id: 'summary', label: 'summary', tick: 'summary', keeps: 'a short bio, selected papers, titles' },
  { id: 'full', label: 'full text', tick: 'full', keeps: 'the full bio, every paper, every project' },
  { id: 'lossless', label: 'lossless', tick: 'lossless', keeps: 'nothing left out: abstracts, BibTeX, portrait' },
];

/** The same five settings, described for a blog post (the note under the dial's stops). */
export const POST_KEEPS: readonly string[] = [
  'the post in one line: its title',
  'the tl;dr',
  'the tl;dr and the gist of each section',
  'the whole post, with its contents list',
  'nothing left out: footnotes and references too',
];

/** Level numbers by id, for the page templates (`LEVEL.summary`). Same order as LEVELS. */
export const LEVEL = { line: 0, tldr: 1, summary: 2, full: 3, lossless: 4 } as const;

export const MIN_LEVEL = 0;
export const MAX_LEVEL = LEVELS.length - 1;
/** Where the dial rests when the URL does not say: the tl;dr (the owner's choice; it was "summary" at first). */
export const DEFAULT_LEVEL = 1;

export function isLevel(value: number): boolean {
  return Number.isInteger(value) && value >= MIN_LEVEL && value <= MAX_LEVEL;
}

/** Any number to the nearest valid level; not-a-number falls back to the default. */
export function clampLevel(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_LEVEL;
  return Math.min(MAX_LEVEL, Math.max(MIN_LEVEL, Math.round(value)));
}

function requireLevel(level: number, name: string): void {
  if (!isLevel(level)) throw new RangeError(`${name}: ${level} is not a dial level (${MIN_LEVEL}–${MAX_LEVEL})`);
}

function bareHash(hash: string): string {
  return hash.replace(/^#/, '').toLowerCase();
}

/**
 * Every hash value that names a level ("summary" and "2" both mean level 2).
 * The page's inline start-up script is handed this same table, so it cannot disagree.
 */
export function levelLookup(): Readonly<Record<string, number>> {
  return Object.fromEntries(LEVELS.flatMap((level, index) => [[level.id, index], [String(index), index]]));
}

/** "#summary" or "#2" to a level; null for any other hash (the page has ordinary anchors too). */
export function parseLevelHash(hash: string): number | null {
  const table = levelLookup();
  const raw = bareHash(hash);
  return Object.hasOwn(table, raw) ? table[raw] : null;
}

/**
 * The level to show after the URL hash changed while the page is open: the level it
 * names; the resting level when the hash is gone (Back to the bare URL); otherwise
 * unchanged, because the hash is a link to a place on the page.
 */
export function levelAfterHashChange(hash: string, current: number): number {
  const linked = parseLevelHash(hash);
  if (linked !== null) return linked;
  return bareHash(hash) === '' ? DEFAULT_LEVEL : current;
}

export function levelHash(level: number): string {
  requireLevel(level, 'levelHash');
  return `#${LEVELS[level].id}`;
}

/** The `data-l` value for a block shown from level `from` up to and including `to`. */
export function levelsFrom(from: number, to: number = MAX_LEVEL): string {
  requireLevel(from, 'levelsFrom');
  requireLevel(to, 'levelsFrom');
  if (from > to) throw new RangeError(`levelsFrom: ${from} is above ${to}`);
  return Array.from({ length: to - from + 1 }, (_, i) => from + i).join(' ');
}

/** Whether a block with this `data-l` value is shown at `level`. No value means always. */
export function isShownAt(levels: string | null | undefined, level: number): boolean {
  if (levels === null || levels === undefined) return true;
  return levels.split(' ').includes(String(level));
}

/** Every level passed on the way from `from` to `to` (without `from` itself). */
export function pathBetween(from: number, to: number): number[] {
  const direction = to >= from ? 1 : -1;
  return Array.from({ length: Math.abs(to - from) }, (_, i) => from + direction * (i + 1));
}

/** Spoken value for the slider, e.g. "summary, level 2 of 4". */
export function describeLevel(level: number): string {
  requireLevel(level, 'describeLevel');
  return `${LEVELS[level].label}, level ${level} of ${MAX_LEVEL}`;
}
