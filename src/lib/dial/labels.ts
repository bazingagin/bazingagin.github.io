// Small wording helpers for the counts the dial shows at its compressed settings.

import type { Repeat } from './lz77';

const YEAR_RANGE_DASH = '–';
const PERCENT = 100;
const LINE_BREAK_MARK = ' ⏎ ';
const ELLIPSIS = '…';

/** "1 paper", "15 papers". */
export function plural(count: number, singular: string, pluralForm: string = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}

/** "2018–2026" for a list of years, a single year when they are all the same, "" for none. */
export function yearSpan(years: readonly number[]): string {
  if (years.length === 0) return '';
  const first = Math.min(...years);
  const last = Math.max(...years);
  return first === last ? String(first) : `${first}${YEAR_RANGE_DASH}${last}`;
}

/** A venue tag that always carries its year: "CVPR 2026", "Tech Report 2025", or just "2020". */
export function venueLabel(abbr: string, year: number): string {
  if (abbr === '') return String(year);
  return abbr.includes(String(year)) ? abbr : `${abbr} ${year}`;
}

/** A stretch of page text for a one-line readout: line breaks marked, long text cut. */
export function excerpt(text: string, maxLength: number): string {
  if (!Number.isInteger(maxLength) || maxLength < 1) throw new RangeError(`excerpt: maxLength must be at least 1, got ${maxLength}`);
  const oneLine = text.replaceAll('\n', LINE_BREAK_MARK);
  return oneLine.length <= maxLength ? oneLine : `${oneLine.slice(0, maxLength).trimEnd()}${ELLIPSIS}`;
}

/** "67%" for 2 of 3; "0%" when there is no total. */
export function percent(part: number, total: number): string {
  return `${total === 0 ? 0 : Math.round((part / total) * PERCENT)}%`;
}

/** A back-reference in words: "16 characters, copied from 1,204 back". */
export function describeRepeat(repeat: Repeat): string {
  return `${plural(repeat.length, 'character')}, copied from ${repeat.distance.toLocaleString('en-US')} back`;
}
