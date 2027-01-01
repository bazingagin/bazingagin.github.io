// The numbers on the dial's bar: bytes of the text on screen, the same text gzipped by
// the browser, their ratio, and how far the shown text is from the lossless page
// (normalized compression distance, the metric from the gzip + kNN paper).
import { gzipSize } from '../lib/dial/gzip';
import { compressionStats, describeSaving, fitsGzipWindow, formatBytes, formatRatio, utf8Length, type CompressionStats } from '../lib/dial/stats';
import { measureNcd } from '../lib/shell/ncd';

export interface MeterParts {
  readonly raw: HTMLElement;
  readonly gzip: HTMLElement;
  readonly ratio: HTMLElement;
  readonly ncd: HTMLElement;
}

interface Reading {
  readonly stats: CompressionStats;
  /** NCD between the shown text and the lossless text; null when the page is too long for gzip to compare. */
  readonly distance: number | null;
}

export interface Meter {
  readonly show: (shown: string, lossless: string) => void;
}

const DISTANCE_DECIMALS = 2;
const NO_VALUE = '–';
const TOO_LONG_FOR_NCD = 'The whole page is now longer than gzip’s 32 KiB window, so gzip can no longer compare it with itself.';

async function measure(shown: string, lossless: string): Promise<Reading> {
  const report = await measureNcd(shown, lossless, gzipSize);
  // A real compressor can land a hair below zero; a distance cannot.
  const distance = fitsGzipWindow(utf8Length(lossless)) ? Math.max(0, report.distance) : null;
  return { stats: compressionStats(utf8Length(shown), report.cx), distance };
}

function render(parts: MeterParts, reading: Reading): void {
  const { stats } = reading;
  parts.raw.textContent = formatBytes(stats.rawBytes);
  parts.gzip.textContent = formatBytes(stats.gzipBytes);
  parts.ratio.textContent = formatRatio(stats.ratio);
  parts.ncd.textContent = reading.distance === null ? NO_VALUE : reading.distance.toFixed(DISTANCE_DECIMALS);
  parts.ncd.title = reading.distance === null ? TOO_LONG_FOR_NCD : '';
  // The ratio in words ("gzip saves 45%") is the tooltip of the two cells it is about.
  parts.gzip.title = describeSaving(stats);
  parts.ratio.title = describeSaving(stats);
}

/** gzip could not run (no CompressionStream, or it failed): show what is still known, and say why. */
function renderFailure(parts: MeterParts, shown: string, cause: unknown): void {
  parts.raw.textContent = formatBytes(utf8Length(shown));
  // The empty cells say why when pointed at: the reason must not get lost.
  const reason = `gzip unavailable: ${cause instanceof Error ? cause.message : String(cause)}`;
  [parts.gzip, parts.ratio, parts.ncd].forEach((cell) => {
    cell.textContent = NO_VALUE;
    cell.title = reason;
  });
}

export function createMeter(parts: MeterParts): Meter {
  // Measuring is asynchronous; only the answer to the latest question is shown.
  let latest = 0;
  const show = (shown: string, lossless: string): void => {
    latest += 1;
    const mine = latest;
    measure(shown, lossless).then(
      (reading) => {
        if (mine === latest) render(parts, reading);
      },
      (cause: unknown) => {
        if (mine === latest) renderFailure(parts, shown, cause);
      },
    );
  };
  return { show };
}
