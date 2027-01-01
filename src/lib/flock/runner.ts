// Runs a flock on a <canvas>: animation loop, resizing, pointer-as-hawk,
// pausing when the tab is hidden, and respect for reduced-motion.
import { DEFAULT_PARAMS } from './params';
import { drawFlock } from './render';
import { seededRng } from './rng';
import { wanderingRoost } from './roost';
import { assignTargets, pickPoints } from './shapes';
import { centroid, polarization } from './stats';
import { allocFlock, createFlock, resizeFlock, stepFlock } from './step';
import type { Flock, FlockParams, Point, Rng } from './types';

export interface RunnerOptions {
  readonly count: number;
  readonly params?: FlockParams;
  /** Dart length in CSS px. */
  readonly birdSize?: number;
  readonly seed?: number;
}

export interface FlockStats {
  readonly count: number;
  readonly polarization: number;
  readonly fps: number;
  readonly running: boolean;
}

const POINTER_IDLE_MS = 1400; // the hawk leaves when the pointer stops moving
const SCATTER_MS = 650;
// Settle the flock before the first (or only) frame, without stalling page load:
// a fixed budget of bird-steps, so a big flock simply warms up for fewer steps.
const WARMUP_BUDGET = 60_000;
const WARMUP_MIN_STEPS = 60;
const WARMUP_MAX_STEPS = 300;
const MAX_DPR = 2;

export class FlockRunner {
  params: FlockParams;
  private flock: Flock;
  private spare: Flock;
  private readonly rng: Rng;
  private readonly ctx: CanvasRenderingContext2D;
  private width = 1;
  private height = 1;
  private frame = 0;
  private last = 0;
  private time = 0;
  private fps = 60;
  /** True from start() until stop(), even while a hidden tab has the loop paused. */
  private wanted = false;
  private pointer: Point | null = null;
  private pointerAt = 0;
  private scatter: { point: Point; until: number } | null = null;
  private targets: Float32Array | null = null;
  private color = '#1b1b19';
  private readonly birdSize: number;
  private readonly observer: ResizeObserver;
  private readonly cleanup: Array<() => void> = [];

  constructor(private readonly canvas: HTMLCanvasElement, opts: RunnerOptions) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('FlockRunner: 2D canvas is not available');
    this.ctx = ctx;
    this.params = opts.params ?? DEFAULT_PARAMS;
    this.birdSize = opts.birdSize ?? 8;
    this.rng = seededRng(opts.seed ?? Date.now());
    this.measure();
    this.flock = createFlock(opts.count, this.width, this.height, this.rng);
    this.spare = allocFlock(opts.count);
    this.refreshStyle();
    this.warmUp();

    this.observer = new ResizeObserver(() => this.onResize());
    this.observer.observe(canvas);
    this.listen(window, 'pointermove', (e) => this.onPointer(e as PointerEvent));
    this.listen(window, 'pointerdown', (e) => this.onPointer(e as PointerEvent));
    this.listen(document, 'pointerleave', () => (this.pointer = null));
    this.listen(document, 'visibilitychange', () => this.onVisibility());
  }

  get running(): boolean {
    return this.frame !== 0;
  }

  get count(): number {
    return this.flock.count;
  }

  start(): void {
    this.wanted = true;
    if (this.running || document.hidden) return; // a hidden tab starts when it is shown
    if (this.canvas.clientWidth > 0) this.measure();
    this.last = performance.now();
    this.frame = requestAnimationFrame(this.tick);
  }

  stop(): void {
    this.wanted = false;
    this.pause();
  }

  private pause(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  destroy(): void {
    this.stop();
    this.observer.disconnect();
    this.cleanup.forEach((off) => off());
  }

  setCount(count: number): void {
    const next = Math.max(1, Math.round(count));
    this.flock = resizeFlock(this.flock, next, this.width, this.height, this.rng);
    this.spare = allocFlock(next);
    this.targets = null;
    if (!this.running) this.draw();
  }

  /** Send the flock flying apart from its own middle. */
  burst(): void {
    this.scatter = { point: centroid(this.flock), until: performance.now() + SCATTER_MS };
  }

  /** Settle (part of) the flock onto a set of points, or pass null to release it. */
  form(points: Float32Array | null, fraction = 1): void {
    if (!points || points.length < 2) {
      this.targets = null;
      return;
    }
    const wanted = Math.round(this.flock.count * fraction);
    this.targets = assignTargets(this.flock, pickPoints(points, wanted), fraction);
  }

  /** Re-read the bird colour from CSS (call after a theme change). */
  refreshStyle(): void {
    this.color = getComputedStyle(this.canvas).getPropertyValue('--bird').trim() || this.color;
    if (!this.running) this.draw();
  }

  stats(): FlockStats {
    return { count: this.flock.count, polarization: polarization(this.flock), fps: this.fps, running: this.running };
  }

  private listen(target: EventTarget, type: string, handler: (e: Event) => void): void {
    target.addEventListener(type, handler, { passive: true });
    this.cleanup.push(() => target.removeEventListener(type, handler));
  }

  private measure(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    this.width = Math.max(1, this.canvas.clientWidth);
    this.height = Math.max(1, this.canvas.clientHeight);
    this.canvas.width = Math.round(this.width * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  private onResize(): void {
    if (this.canvas.clientWidth === 0) return; // hidden: keep the last real size
    this.measure();
    this.targets = null;
    if (!this.running) this.draw();
  }

  private onPointer(e: PointerEvent): void {
    const rect = this.canvas.getBoundingClientRect();
    this.pointer = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    this.pointerAt = performance.now();
  }

  private onVisibility(): void {
    if (document.hidden) this.pause();
    else if (this.wanted) this.start();
  }

  private threats(now: number): Point[] {
    const threats: Point[] = [];
    if (this.pointer && now - this.pointerAt < POINTER_IDLE_MS) threats.push(this.pointer);
    if (this.scatter) {
      if (now < this.scatter.until) threats.push(this.scatter.point);
      else this.scatter = null;
    }
    return threats;
  }

  private advance(dt: number, now: number): void {
    this.time += dt;
    const bursting = this.scatter !== null && now < this.scatter.until;
    const params = bursting ? { ...this.params, fleeRadius: this.params.fleeRadius * 3 } : this.params;
    const world = {
      width: this.width,
      height: this.height,
      roost: wanderingRoost(this.time, this.width, this.height),
      threats: this.threats(now),
      targets: this.targets,
    };
    const next = stepFlock(this.flock, params, world, dt, this.rng, this.spare);
    this.spare = this.flock;
    this.flock = next;
  }

  private warmUp(): void {
    const steps = Math.min(WARMUP_MAX_STEPS, Math.max(WARMUP_MIN_STEPS, Math.round(WARMUP_BUDGET / this.flock.count)));
    for (let s = 0; s < steps; s++) this.advance(1 / 30, 0);
    this.draw();
  }

  private draw(): void {
    this.ctx.clearRect(0, 0, this.width, this.height);
    drawFlock(this.ctx, this.flock, { color: this.color, size: this.birdSize, time: this.time });
  }

  private readonly tick = (now: number): void => {
    const dt = (now - this.last) / 1000;
    this.last = now;
    if (dt > 0) this.fps += (1 / dt - this.fps) * 0.05;
    this.advance(dt, now);
    this.draw();
    this.frame = requestAnimationFrame(this.tick);
  };
}

export function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}
