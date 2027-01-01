// X-ray: tint every stretch of visible text that repeats something earlier, the way
// the first stage of gzip (LZ77) sees it. Pointing at a tinted phrase shows the
// earlier copy it would be replaced by. Painted with the CSS Custom Highlight API,
// so the text itself is never touched; where that API is missing the control stays hidden.
import { describeRepeat, excerpt, percent } from '../lib/dial/labels';
import { coveredLength, findRepeats, repeatAt, sizeClass, type Repeat, type RepeatSize } from '../lib/dial/lz77';
import { indexOfSource, slicesFor } from '../lib/dial/visible-text';
import type { Snapshot } from './collect';
import { charUnderPoint } from './pointer';

export interface XrayParts {
  /** Wrapper of the control; hidden in the HTML until the browser is known to support it. */
  readonly box: HTMLElement;
  readonly toggle: HTMLInputElement;
  readonly info: HTMLElement;
  /** The text being x-rayed. */
  readonly content: HTMLElement;
}

export interface Xray {
  /** Tell the x-ray what is on screen now. */
  readonly update: (snapshot: Snapshot) => void;
}

interface Scan {
  readonly snapshot: Snapshot;
  readonly repeats: readonly Repeat[];
  readonly tokenOf: ReadonlyMap<Node, number>;
  readonly summary: string;
}

/** Highlight names; styled in dial.css with ::highlight(). */
const TINT: Readonly<Record<RepeatSize, string>> = { short: 'dl-repeat-short', medium: 'dl-repeat-medium', long: 'dl-repeat-long' };
const HERE = 'dl-repeat-here';
const SOURCE = 'dl-repeat-source';
const ON_TOP = 1;
const EXCERPT_LENGTH = 36;

function supportsXray(): boolean {
  return typeof Highlight !== 'undefined' && typeof StaticRange !== 'undefined' && typeof CSS !== 'undefined' && 'highlights' in CSS;
}

function rangesFor(snapshot: Snapshot, start: number, end: number): StaticRange[] {
  return slicesFor(snapshot.visible, start, end).flatMap((slice) => {
    const node = snapshot.nodes[slice.token];
    return node ? [new StaticRange({ startContainer: node, startOffset: slice.from, endContainer: node, endOffset: slice.to })] : [];
  });
}

function scan(snapshot: Snapshot): Scan {
  const repeats = findRepeats(snapshot.visible.text);
  const share = percent(coveredLength(repeats), snapshot.visible.text.length);
  return {
    snapshot,
    repeats,
    tokenOf: new Map(snapshot.nodes.flatMap((node, index) => (node ? [[node, index] as const] : []))),
    summary: `${share} of this text repeats earlier text.`,
  };
}

function tint(found: Scan): void {
  const groups: Readonly<Record<RepeatSize, Highlight>> = { short: new Highlight(), medium: new Highlight(), long: new Highlight() };
  found.repeats.forEach((repeat) => {
    const group = groups[sizeClass(repeat.length)];
    rangesFor(found.snapshot, repeat.start, repeat.start + repeat.length).forEach((range) => group.add(range));
  });
  (Object.keys(TINT) as RepeatSize[]).forEach((size) => CSS.highlights.set(TINT[size], groups[size]));
}

function spotlight(name: string, ranges: readonly StaticRange[]): void {
  const highlight = new Highlight(...ranges);
  highlight.priority = ON_TOP;
  CSS.highlights.set(name, highlight);
}

/** Light up one repeat and the earlier copy it points at; returns the line that describes it. */
function pointAt(found: Scan, repeat: Repeat): string {
  const end = repeat.start + repeat.length;
  spotlight(HERE, rangesFor(found.snapshot, repeat.start, end));
  spotlight(SOURCE, rangesFor(found.snapshot, repeat.start - repeat.distance, end - repeat.distance));
  return `“${excerpt(found.snapshot.visible.text.slice(repeat.start, end), EXCERPT_LENGTH)}” ${describeRepeat(repeat)}`;
}

function repeatUnder(found: Scan, x: number, y: number): Repeat | null {
  const hit = charUnderPoint(x, y);
  const token = hit ? found.tokenOf.get(hit.node) : undefined;
  if (!hit || token === undefined) return null;
  const index = indexOfSource(found.snapshot.visible, token, hit.offset);
  return index === null ? null : repeatAt(found.repeats, index);
}

export function createXray(parts: XrayParts): Xray {
  if (!supportsXray()) return { update: () => undefined };
  parts.box.hidden = false;
  let latest: Snapshot | null = null;
  let found: Scan | null = null;
  let pointed: Repeat | null = null;

  const unpoint = (): void => {
    pointed = null;
    [HERE, SOURCE].forEach((name) => CSS.highlights.delete(name));
    parts.info.textContent = found?.summary ?? '';
  };
  const refresh = (): void => {
    Object.values(TINT).forEach((name) => CSS.highlights.delete(name));
    found = parts.toggle.checked && latest ? scan(latest) : null;
    parts.box.toggleAttribute('data-on', found !== null);
    unpoint();
    if (found) tint(found);
  };
  const probe = (x: number, y: number): void => {
    const repeat = found ? repeatUnder(found, x, y) : null;
    if (repeat === pointed) return;
    if (!found || !repeat) {
      unpoint();
      return;
    }
    pointed = repeat;
    parts.info.textContent = pointAt(found, repeat);
  };

  parts.toggle.addEventListener('change', refresh);
  parts.content.addEventListener('pointermove', (event) => probe(event.clientX, event.clientY));
  parts.content.addEventListener('pointerdown', (event) => probe(event.clientX, event.clientY));
  // A finger lifting also "leaves"; keep what was tapped until the next tap.
  parts.content.addEventListener('pointerleave', (event) => (event.pointerType === 'mouse' ? unpoint() : undefined));
  return {
    update: (snapshot) => {
      latest = snapshot;
      refresh();
    },
  };
}
