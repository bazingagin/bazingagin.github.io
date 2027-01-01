// The starlings under the name: the one thing on the page the dial does not compress.
// A small flock (src/lib/dial/strip-flock.ts) flies in a strip of sky. The pointer is a
// hawk. Turning the dial towards "one line" squeezes the flock into a ball, and it
// springs straight back out. This file is the canvas side: drawing, the frame loop,
// and flying only while there is something to see.
import type { Sky } from '../lib/dial/flock-state';
import { StripFlock } from '../lib/dial/strip-flock';
import { drawFlock } from '../lib/flock/render';
import type { Point } from '../lib/flock/types';

export interface FlockView {
  /** The birds and their rules. After changing them, call `refresh`. */
  readonly sim: StripFlock;
  /** Draw now if the flock is standing still, so a change to it shows. */
  readonly refresh: () => void;
  /** Squeeze the flock and let it spring back: the dial is compressing. */
  readonly squeeze: () => void;
  /** Read the bird colour again (after a theme change). */
  readonly repaint: () => void;
  /** Keep this many pixels at the bottom of the strip clear of birds (the note lies there). */
  readonly reserve: (pixels: number) => void;
  /** Whether the flock is being held still (by the visitor, or from the start for a reader who asked for calm). */
  readonly held: () => boolean;
  readonly hold: (still: boolean) => void;
}

const BIRD_SIZE_PX = 6;
const MAX_DPR = 2;
/** The least sky the flock is ever left with, however much is reserved. */
const MIN_SKY_PX = 40;
/** The hawk leaves when the pointer stops moving. */
const POINTER_IDLE_MS = 1400;
const MS_PER_SECOND = 1000;
const FALLBACK_COLOR = '#1b1b19';

/** Match the canvas's pixels to its size on the page; returns that size in CSS pixels. */
function sizeOf(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D): Sky {
  const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
  const sky = { width: Math.max(1, canvas.clientWidth), height: Math.max(1, canvas.clientHeight) };
  canvas.width = Math.round(sky.width * dpr);
  canvas.height = Math.round(sky.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return sky;
}

/** Where the pointer last moved, relative to the canvas, until it has been still for a while. */
function watchPointer(canvas: HTMLCanvasElement): (now: number) => Point | null {
  let seen: { readonly point: Point; readonly at: number } | null = null;
  const note = (event: PointerEvent): void => {
    const box = canvas.getBoundingClientRect();
    seen = { point: { x: event.clientX - box.left, y: event.clientY - box.top }, at: performance.now() };
  };
  window.addEventListener('pointermove', note, { passive: true });
  return (now) => (seen && now - seen.at < POINTER_IDLE_MS ? seen.point : null);
}

/** Calls `frame` once per animation frame, with the seconds since the last one, while switched on. */
interface Loop {
  readonly running: () => boolean;
  readonly run: (on: boolean) => void;
}

function createLoop(frame: (dt: number, now: number) => void): Loop {
  let handle = 0;
  let last = 0;
  const tick = (now: number): void => {
    // A frame's own time can lie a hair before the moment the loop was switched on.
    frame(Math.max(0, now - last) / MS_PER_SECOND, now);
    last = now;
    handle = requestAnimationFrame(tick);
  };
  const run = (on: boolean): void => {
    if (on && handle === 0) {
      last = performance.now();
      handle = requestAnimationFrame(tick);
    } else if (!on && handle !== 0) {
      cancelAnimationFrame(handle);
      handle = 0;
    }
  };
  return { running: () => handle !== 0, run };
}

/** Tells `changed` whether there is anything to see: false while scrolled away or in a hidden tab. */
function watchVisibility(canvas: HTMLCanvasElement, changed: (visible: boolean) => void): void {
  let inView = true;
  const report = (): void => changed(inView && !document.hidden);
  new IntersectionObserver((entries) => {
    inView = entries.some((entry) => entry.isIntersecting);
    report();
  }).observe(canvas);
  document.addEventListener('visibilitychange', report);
  report();
}

/** Decides when the flock flies: while it can be seen, and is not being held still. */
function createFlight(canvas: HTMLCanvasElement, loop: Loop): Pick<FlockView, 'held' | 'hold'> {
  let visible = true;
  // A reader who asked for less motion gets a still flock, and a play button (see flock-tune.ts).
  let still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const sync = (): void => loop.run(visible && !still);
  watchVisibility(canvas, (seen) => {
    visible = seen;
    sync();
  });
  return {
    held: () => still,
    hold: (on) => {
      still = on;
      sync();
    },
  };
}

export function createFlockView(canvas: HTMLCanvasElement): FlockView {
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('the 2D canvas is not available');
  const hawk = watchPointer(canvas);
  let sky = sizeOf(canvas, ctx);
  const sim = new StripFlock(sky);
  let color = FALLBACK_COLOR;
  let reserved = 0;

  const draw = (): void => {
    ctx.clearRect(0, 0, sky.width, sky.height);
    drawFlock(ctx, sim.birds, { color, size: BIRD_SIZE_PX, time: sim.time });
  };
  const loop = createLoop((dt, now) => {
    sim.advance(dt, now, { width: sky.width, height: Math.max(MIN_SKY_PX, sky.height - reserved) }, hawk(now));
    draw();
  });
  const refresh = (): void => (loop.running() ? undefined : draw());
  const repaint = (): void => {
    color = getComputedStyle(canvas).getPropertyValue('--bird').trim() || FALLBACK_COLOR;
    refresh();
  };

  repaint();
  new ResizeObserver(() => {
    if (canvas.clientWidth === 0) return; // not laid out: keep the last real size
    sky = sizeOf(canvas, ctx);
    sim.fit(sky);
    refresh();
  }).observe(canvas);

  return {
    sim,
    refresh,
    // Only a flock that is flying can be squeezed (not one out of view, or held still).
    squeeze: () => (loop.running() ? sim.squeeze(performance.now()) : undefined),
    repaint,
    reserve: (pixels) => {
      reserved = Math.max(0, pixels);
    },
    ...createFlight(canvas, loop),
  };
}
