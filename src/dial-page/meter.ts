// The numbers in the margin: bytes of the text on screen, the same text gzipped by
// the browser, their ratio, and how far the shown text is from the lossless page
// (normalized compression distance, the metric from the gzip + kNN paper).
import { gzipSize } from '../lib/dial/gzip';
import { compressionStats, describeSaving, fitsGzipWindow, formatBytes, formatRatio, meterFill, utf8Length, type CompressionStats } from '../lib/dial/stats';
import { measureNcd } from '../lib/shell/ncd';

export interface MeterParts {
  readonly raw: HTMLElement;
  readonly gzip: HTMLElement;
  readonly ratio: HTMLElement;
  readonly ncd: HTMLElement;
  readonly bar: HTMLElement;
  readonly fill: HTMLElement;
  readonly note: HTMLElement;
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
  parts.fill.style.setProperty('--fill', String(meterFill(stats.ratio)));
  parts.bar.toggleAttribute('data-over', stats.gzipBytes > stats.rawBytes);
  parts.note.textContent = describeSaving(stats);
}

/** gzip could not run (no CompressionStream, or it failed): show what is still known, and say why. */
function renderFailure(parts: MeterParts, shown: string, cause: unknown): void {
  parts.raw.textContent = formatBytes(utf8Length(shown));
  [parts.gzip, parts.ratio, parts.ncd].forEach((cell) => {
    cell.textContent = NO_VALUE;
  });
  parts.fill.style.setProperty('--fill', '0');
  parts.bar.removeAttribute('data-over');
  parts.note.textContent = `gzip unavailable: ${cause instanceof Error ? cause.message : String(cause)}`;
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
