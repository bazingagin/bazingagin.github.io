// Runs the sampler on the page: keeps its state (src/lib/denoise/sampler.ts), notices
// regions scrolling into view, and writes each region's noise level to CSS. Frames are
// only requested while something is changing; a resolved page costs nothing.
import { planExperts, planRegions, type ExpertPlan, type RegionPlan } from '../lib/denoise/experts';
import { nextSeed } from '../lib/denoise/rng';
import {
  createSampler,
  expertMeters,
  globalT,
  isAnimating,
  markSeen,
  regionU,
  resampleExpert,
  revealAll,
  scrubTo,
  settle,
  startRun,
  type SamplerState,
} from '../lib/denoise/sampler';
import { T_MAX, visualsAt } from '../lib/denoise/schedule';
import type { Scene } from './scene';
import { paintTiles } from './tiles';

const NOISY_CLASS = 'is-noisy';
/* Set once a region has been on screen; denoise.css only animates the grain of seen regions. */
const SEEN_CLASS = 'is-seen';
/** A region counts as seen once its top is a little inside the bottom edge of the viewport. */
const SEEN_ROOT_MARGIN = '0px 0px -6% 0px';
// The grain animation in denoise.css (dn-boil): its length and number of steps.
const BOIL_MS = 540;
const BOIL_STEPS = 6;
const VEIL_PROPERTY = '--dn-veil';
const GRAIN_PROPERTY = '--dn-grain';
const BLUR_PROPERTY = '--dn-blur';
const PHASE_PROPERTY = '--dn-phase';

export interface Frame {
  /** Global timestep, T_MAX (noise) to 0 (clean). */
  readonly t: number;
  /** Expert id -> mean timestep of its regions. */
  readonly meters: Readonly<Record<string, number>>;
  readonly seed: number;
  /** True while a run is walking the timestep down to 0. */
  readonly running: boolean;
}

export interface EngineOptions {
  readonly scene: Scene;
  readonly seed: number;
  readonly startT: number;
  /** Start with every region already revealed (a pinned timestep, or a late start). */
  readonly revealed: boolean;
  readonly onFrame: (frame: Frame) => void;
}

function paintRegion(element: HTMLElement, u: number): void {
  if (u <= 0) {
    element.classList.remove(NOISY_CLASS);
    [VEIL_PROPERTY, GRAIN_PROPERTY, BLUR_PROPERTY].forEach((property) => element.style.removeProperty(property));
    return;
  }
  const visuals = visualsAt(u);
  element.classList.add(NOISY_CLASS);
  element.style.setProperty(VEIL_PROPERTY, String(visuals.veil));
  element.style.setProperty(GRAIN_PROPERTY, String(visuals.grain));
  element.style.setProperty(BLUR_PROPERTY, String(visuals.blur));
}

export class DenoiseEngine {
  private readonly scene: Scene;
  private readonly onFrame: (frame: Frame) => void;
  private readonly indexOf: ReadonlyMap<Element, number>;
  private readonly observer: IntersectionObserver;
  private state: SamplerState;
  private seed: number;
  private experts: readonly ExpertPlan[] = [];
  private regions: readonly RegionPlan[] = [];
  private delays: ReadonlyMap<string, number> = new Map();
  private painted: readonly number[] = [];
  private frameId = 0;
  private stopped = false;
  /** False if the browser could not draw the grain tiles. */
  private grain = true;

  constructor(options: EngineOptions) {
    this.scene = options.scene;
    this.onFrame = options.onFrame;
    this.seed = options.seed;
    this.indexOf = new Map(this.scene.regions.map((region, index) => [region, index]));
    this.observer = new IntersectionObserver(this.onIntersect, { rootMargin: SEEN_ROOT_MARGIN });
    const now = performance.now();
    const initial = createSampler(this.scene.regions.length, options.startT);
    this.state = options.revealed ? revealAll(initial, now) : initial;
    this.plan();
    this.scene.regions.forEach((region, index) => {
      region.style.setProperty(PHASE_PROPERTY, `${-(index % BOIL_STEPS) * (BOIL_MS / BOIL_STEPS)}ms`);
      if (options.revealed) region.classList.add(SEEN_CLASS);
      else this.observer.observe(region);
    });
    // Paint once right away, so the page is already noise when it is first shown.
    this.frame(now);
  }

  /** True if the grain could be drawn (otherwise regions resolve with veil and blur only). */
  get hasGrain(): boolean {
    return this.grain;
  }

  /** The visitor set the timestep by hand. */
  scrub(t: number): void {
    this.state = scrubTo(this.state, t);
    this.kick();
  }

  /** Freeze a run where it is (the visitor took hold of the slider). */
  hold(): void {
    this.scrub(globalT(this.state, performance.now()));
  }

  /** Walk the timestep down to 0, from `from` or from wherever it is now. */
  run(from?: number): void {
    this.state = startRun(this.state, performance.now(), from);
    this.kick();
  }

  /** New seed, new noise, and the whole page is sampled again from pure noise. */
  resample(): void {
    this.seed = nextSeed(this.seed);
    this.plan();
    this.run(T_MAX);
  }

  /** One expert samples its own section again. Unknown ids are ignored. */
  resampleExpert(id: string): void {
    if (!this.delays.has(id)) return;
    this.state = resampleExpert(this.state, id, performance.now());
    this.kick();
  }

  /** Show the current state again (something on the page changed, e.g. a list was filtered). */
  refresh(): void {
    this.kick();
  }

  /** Draw the grain tiles again (after a theme change, their colours are different). */
  repaintTiles(): void {
    this.grain = paintTiles(this.scene.sections, this.experts);
  }

  /** Turn the effect off for good and leave the finished page. */
  stop(): void {
    this.stopped = true;
    cancelAnimationFrame(this.frameId);
    this.frameId = 0;
    this.observer.disconnect();
    this.scene.regions.forEach((region) => paintRegion(region, 0));
    this.painted = this.scene.regions.map(() => 0);
  }

  /** Everything that follows from the seed: the experts' order, their noise, the regions' lags. */
  private plan(): void {
    this.experts = planExperts([...this.scene.sections.keys()], this.seed);
    this.regions = planRegions(this.scene.regionExperts, this.seed);
    this.delays = new Map(this.experts.map((expert) => [expert.id, expert.delay]));
    this.repaintTiles();
  }

  private kick(): void {
    if (!this.stopped && !this.frameId) this.frameId = requestAnimationFrame(this.frame);
  }

  /** A region that has never been seen and is not laid out (display: none) cannot come into view. */
  private isAbsent(index: number): boolean {
    return this.state.revealAt[index] === null && this.scene.regions[index].getClientRects().length === 0;
  }

  private readonly onIntersect = (entries: readonly IntersectionObserverEntry[]): void => {
    const seen = entries
      .filter((entry) => entry.isIntersecting)
      .flatMap((entry) => this.indexOf.get(entry.target) ?? [])
      .sort((a, b) => a - b);
    if (seen.length === 0) return;
    seen.forEach((index) => {
      this.observer.unobserve(this.scene.regions[index]);
      this.scene.regions[index].classList.add(SEEN_CLASS);
    });
    this.state = markSeen(this.state, seen, performance.now());
    this.kick();
  };

  private readonly frame = (now: number): void => {
    this.frameId = 0;
    this.state = settle(this.state, now);
    const levels = this.regions.map((region) => regionU(this.state, region, this.delays.get(region.expert) ?? 0, now));
    levels.forEach((u, index) => {
      if (u !== this.painted[index]) paintRegion(this.scene.regions[index], u);
    });
    this.painted = levels;
    const absent = this.regions.map((region) => this.isAbsent(region.index));
    this.onFrame({
      t: globalT(this.state, now),
      meters: expertMeters(this.regions, levels, absent),
      seed: this.seed,
      running: this.state.run !== null,
    });
    if (isAnimating(this.state, now)) this.kick();
  };
}
