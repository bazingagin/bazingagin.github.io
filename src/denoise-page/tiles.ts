// Draws each expert's grain tile and hands it to CSS as --dn-tile on that expert's section.
// The colours come from the design tokens, so the tiles are drawn again when the theme changes.
import type { ExpertPlan } from '../lib/denoise/experts';
import { makeGrain, parseColor, type Rgb } from '../lib/denoise/grain';

/** Tile edge in grain pixels. denoise.css draws it at three times this size (--dn-tile-px). */
const TILE_SIZE = 64;
/** Used only if a token cannot be read as a colour. */
const FALLBACK_INK: Rgb = { r: 27, g: 27, b: 25 };
const INK_TOKEN = '--ink';
const ACCENT_TOKEN = '--dn-c';
const TILE_PROPERTY = '--dn-tile';

function readColor(element: Element, token: string, fallback: Rgb): Rgb {
  return parseColor(getComputedStyle(element).getPropertyValue(token)) ?? fallback;
}

function toDataUrl(pixels: Uint8ClampedArray, size: number): string | null {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  if (!context) return null;
  const image = context.createImageData(size, size);
  image.data.set(pixels);
  context.putImageData(image, 0, 0);
  return canvas.toDataURL('image/png');
}

/**
 * Give every expert's section its own tile. Returns false if the browser cannot draw
 * them (no 2D canvas); the page then resolves with the veil and blur only.
 */
export function paintTiles(sections: ReadonlyMap<string, HTMLElement>, experts: readonly ExpertPlan[]): boolean {
  return experts.every((expert) => {
    const section = sections.get(expert.id);
    if (!section) return true;
    const ink = readColor(section, INK_TOKEN, FALLBACK_INK);
    const accent = readColor(section, ACCENT_TOKEN, ink);
    const url = toDataUrl(makeGrain({ size: TILE_SIZE, seed: expert.seed, ink, accent }), TILE_SIZE);
    if (!url) return false;
    section.style.setProperty(TILE_PROPERTY, `url("${url}")`);
    return true;
  });
}
