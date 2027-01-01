// Numbers for the margin: how many bytes the shown text is, and what gzip makes of it.

export interface CompressionStats {
  readonly rawBytes: number;
  readonly gzipBytes: number;
  /** gzip size / raw size; null when there is no text. Above 1 means gzip made it bigger. */
  readonly ratio: number | null;
}

/** How far back DEFLATE (and so gzip) can point: 32 KiB (RFC 1951). */
export const GZIP_WINDOW_BYTES = 32768;

const BYTES_PER_KB = 1000;
const PERCENT = 100;
const RATIO_DECIMALS = 2;
const NO_VALUE = '–';

export function utf8Length(text: string): number {
  return new TextEncoder().encode(text).length;
}

function requireByteCount(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 0) throw new RangeError(`compressionStats: ${name} must be a whole number of bytes, got ${value}`);
}

export function compressionStats(rawBytes: number, gzipBytes: number): CompressionStats {
  requireByteCount(rawBytes, 'rawBytes');
  requireByteCount(gzipBytes, 'gzipBytes');
  return { rawBytes, gzipBytes, ratio: rawBytes === 0 ? null : gzipBytes / rawBytes };
}

/** Exact count: "2,114 B". */
export function formatBytes(bytes: number): string {
  return `${bytes.toLocaleString('en-US')} B`;
}

/** Compact count for narrow screens: "999 B", "2.1 kB". */
export function formatBytesShort(bytes: number): string {
  if (bytes < BYTES_PER_KB) return `${bytes} B`;
  return `${(bytes / BYTES_PER_KB).toFixed(1)} kB`;
}

export function formatRatio(ratio: number | null): string {
  return ratio === null ? NO_VALUE : ratio.toFixed(RATIO_DECIMALS);
}

/** One plain sentence about what gzip did to the text. */
export function describeSaving(stats: CompressionStats): string {
  if (stats.ratio === null) return 'nothing to compress';
  if (stats.gzipBytes > stats.rawBytes) return `gzip adds ${formatBytes(stats.gzipBytes - stats.rawBytes)}`;
  if (stats.gzipBytes === stats.rawBytes) return 'gzip breaks even';
  return `gzip saves ${Math.round((1 - stats.ratio) * PERCENT)}%`;
}

/**
 * Whether gzip can compare a text of this size with a copy of itself. Past its window
 * it can no longer see the start from the end, and a compression distance to that
 * text stops meaning anything (a text would look far from itself).
 */
export function fitsGzipWindow(bytes: number): boolean {
  return bytes < GZIP_WINDOW_BYTES;
}

/** How much of the meter bar to fill: the ratio, held between 0 and 1. */
export function meterFill(ratio: number | null): number {
  if (ratio === null) return 0;
  return Math.min(1, Math.max(0, ratio));
}
