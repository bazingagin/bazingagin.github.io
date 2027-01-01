import { describe, expect, it } from 'vitest';
import { describeRepeat, excerpt, percent, plural, venueLabel, yearSpan } from './labels';

describe('plural', () => {
  it('adds an s except for exactly one', () => {
    expect(plural(1, 'paper')).toBe('1 paper');
    expect(plural(15, 'paper')).toBe('15 papers');
    expect(plural(0, 'post')).toBe('0 posts');
  });

  it('takes an irregular plural', () => {
    expect(plural(2, 'entry', 'entries')).toBe('2 entries');
  });
});

describe('yearSpan', () => {
  it('spans the earliest and latest year', () => {
    expect(yearSpan([2023, 2018, 2026])).toBe('2018–2026');
  });

  it('is a single year when there is only one', () => {
    expect(yearSpan([2023, 2023])).toBe('2023');
  });

  it('is empty without years', () => {
    expect(yearSpan([])).toBe('');
  });
});

describe('venueLabel', () => {
  it('adds the year to a venue tag that does not carry it', () => {
    expect(venueLabel('Tech Report', 2025)).toBe('Tech Report 2025');
    expect(venueLabel('BEA', 2018)).toBe('BEA 2018');
  });

  it('does not repeat a year the tag already has', () => {
    expect(venueLabel('CVPR 2026', 2026)).toBe('CVPR 2026');
  });

  it('is just the year without a tag', () => {
    expect(venueLabel('', 2020)).toBe('2020');
  });
});

describe('excerpt', () => {
  it('keeps short text as it is', () => {
    expect(excerpt('representations', 40)).toBe('representations');
  });

  it('cuts long text and marks the cut', () => {
    expect(excerpt('good representations remove accidental complexity', 20)).toBe('good representations…');
  });

  it('shows line breaks as a mark instead of breaking the line', () => {
    expect(excerpt('2026\nParis', 40)).toBe('2026 ⏎ Paris');
  });

  it('rejects a length that leaves no room', () => {
    expect(() => excerpt('abc', 0)).toThrow(RangeError);
  });
});

describe('percent', () => {
  it('rounds a share to a whole percentage', () => {
    expect(percent(31, 100)).toBe('31%');
    expect(percent(2, 3)).toBe('67%');
  });

  it('is 0% of nothing', () => {
    expect(percent(0, 0)).toBe('0%');
  });
});

describe('describeRepeat', () => {
  it('reads a back-reference the way a decompressor would', () => {
    expect(describeRepeat({ start: 1500, length: 16, distance: 1204 })).toBe('16 characters, copied from 1,204 back');
  });
});
