// Turn a word into a cloud of points (the filled pixels of its letters), so the
// flock can settle into the shape of the word.

export interface Box {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/**
 * Sample points inside `text` drawn as large as fits in `box`.
 * Returns [x0, y0, x1, y1, ...] in the same coordinates as `box`, row by row.
 */
export function sampleTextPoints(text: string, box: Box, fontFamily: string, step = 5): Float32Array {
  const w = Math.max(1, Math.floor(box.width));
  const h = Math.max(1, Math.floor(box.height));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx || !text) return new Float32Array(0);

  // Fit the text to the box: measure at a reference size, then scale.
  const REFERENCE = 100;
  ctx.font = `700 ${REFERENCE}px ${fontFamily}`;
  const measured = Math.max(1, ctx.measureText(text).width);
  const fontSize = Math.min((w / measured) * REFERENCE, h * 0.9);
  ctx.font = `700 ${fontSize}px ${fontFamily}`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#000';
  ctx.fillText(text, w / 2, h / 2);

  const pixels = ctx.getImageData(0, 0, w, h).data;
  const points: number[] = [];
  for (let y = 0; y < h; y += step) {
    for (let x = 0; x < w; x += step) {
      if (pixels[(y * w + x) * 4 + 3] > 128) points.push(box.x + x, box.y + y);
    }
  }
  return Float32Array.from(points);
}
