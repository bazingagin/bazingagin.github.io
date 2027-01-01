import { describe, expect, it } from 'vitest';
import { GZIP_WINDOW_BYTES, compressionStats, describeSaving, fitsGzipWindow, formatBytes, formatBytesShort, formatRatio, meterFill, utf8Length } from './stats';

describe('utf8Length', () => {
  it('counts bytes, not characters', () => {
    expect(utf8Length('')).toBe(0);
    expect(utf8Length('gzip')).toBe(4);
    expect(utf8Length('I’m')).toBe(5);
    expect(utf8Length('★')).toBe(3);
  });
});

describe('compressionStats', () => {
  it('computes the ratio of gzip size to raw size', () => {
    expect(compressionStats(200, 100)).toEqual({ rawBytes: 200, gzipBytes: 100, ratio: 0.5 });
  });

  it('has no ratio for empty text', () => {
    expect(compressionStats(0, 20).ratio).toBeNull();
  });

  it('rejects sizes that cannot be byte counts', () => {
    expect(() => compressionStats(-1, 5)).toThrow(RangeError);
    expect(() => compressionStats(5, 1.5)).toThrow(RangeError);
    expect(() => compressionStats(Number.NaN, 5)).toThrow(RangeError);
  });
});

describe('formatBytes', () => {
  it('writes exact byte counts with thousands separators', () => {
    expect(formatBytes(45)).toBe('45 B');
    expect(formatBytes(2114)).toBe('2,114 B');
    expect(formatBytes(23456)).toBe('23,456 B');
  });
});

describe('formatBytesShort', () => {
  it('keeps small counts exact and rounds large ones to kB', () => {
    expect(formatBytesShort(45)).toBe('45 B');
    expect(formatBytesShort(999)).toBe('999 B');
    expect(formatBytesShort(2114)).toBe('2.1 kB');
    expect(formatBytesShort(23456)).toBe('23.5 kB');
  });
});

describe('formatRatio', () => {
  it('shows two decimals', () => {
    expect(formatRatio(0.5)).toBe('0.50');
    expect(formatRatio(1.588)).toBe('1.59');
  });

  it('shows a dash when there is no ratio', () => {
    expect(formatRatio(null)).toBe('–');
  });
});

describe('describeSaving', () => {
  it('says how much gzip saves', () => {
    expect(describeSaving(compressionStats(200, 104))).toBe('gzip saves 48%');
  });

  it('says how much gzip adds when the text is too short to squeeze', () => {
    expect(describeSaving(compressionStats(45, 65))).toBe('gzip adds 20 B');
  });

  it('handles the break-even and empty cases', () => {
    expect(describeSaving(compressionStats(50, 50))).toBe('gzip breaks even');
    expect(describeSaving(compressionStats(0, 20))).toBe('nothing to compress');
  });
});

describe('fitsGzipWindow', () => {
  it('is true while gzip can still see the start of the text from its end', () => {
    expect(fitsGzipWindow(0)).toBe(true);
    expect(fitsGzipWindow(20187)).toBe(true);
    expect(fitsGzipWindow(GZIP_WINDOW_BYTES - 1)).toBe(true);
  });

  it('is false once the text is as long as the window', () => {
    expect(fitsGzipWindow(GZIP_WINDOW_BYTES)).toBe(false);
    expect(fitsGzipWindow(50000)).toBe(false);
  });
});

describe('meterFill', () => {
  it('is the ratio, held between 0 and 1', () => {
    expect(meterFill(0.5)).toBe(0.5);
    expect(meterFill(1.6)).toBe(1);
    expect(meterFill(null)).toBe(0);
  });
});
