// Normalized Compression Distance — the metric behind the gzip + kNN paper.
// NCD(x, y) = (C(xy) − min(C(x), C(y))) / max(C(x), C(y)), where C is a compressed length.

export function ncd(cx: number, cy: number, cxy: number): number {
  const longest = Math.max(cx, cy);
  if (!(longest > 0)) throw new RangeError('ncd: compressed lengths must be positive');
  return (cxy - Math.min(cx, cy)) / longest;
}

export interface NcdReport {
  readonly cx: number;
  readonly cy: number;
  readonly cxy: number;
  readonly distance: number;
}

/** Measure two texts with any compressor (`size` returns a compressed length in bytes). */
export async function measureNcd(x: string, y: string, size: (text: string) => Promise<number>): Promise<NcdReport> {
  // The paper joins the two texts with a space before compressing.
  const [cx, cy, cxy] = await Promise.all([size(x), size(y), size(`${x} ${y}`)]);
  return { cx, cy, cxy, distance: ncd(cx, cy, cxy) };
}

/** The three sentences used to explain the idea in the gzip+kNN blog post. */
export const NCD_EXAMPLE = {
  x1: 'US’s Stark Industries has developed a 12-gram flying microrobot.',
  x2: 'The latest tiny flying robot has been unveiled in US.',
  x3: 'Quicksilver won the gold medal in the 400 individual medley.',
} as const;
