// Draw a flock on a 2D canvas. Each bird is a small starling seen from below:
// pointed beak, short square tail and swept-back wings that beat as it flies.
import type { Flock } from './types';
import { wingSpread } from './wing';

export interface FlockStyle {
  readonly color: string;
  /** Body length, beak to tail, in CSS pixels for a mid-sized bird. */
  readonly size: number;
  /** Simulation time in seconds; drives the wing beat. Wings stay open without it. */
  readonly time?: number;
}

/** Where a bird is, which way it faces (unit vector) and how long its body is. */
interface Pose {
  readonly x: number;
  readonly y: number;
  readonly ux: number;
  readonly uy: number;
  readonly size: number;
}

// The silhouette in body lengths: `f` is forward of the bird's centre, `l` is out to the side.
// A starling is stocky: short pointed head, plump body, short square tail and
// triangular wings, which is what makes it look like a four-pointed star in flight.
const BEAK_F = 0.5;
const HEAD = { f: 0.33, l: 0.07 };
const SHOULDER = { f: 0.2, l: 0.11 };
const HIP = { f: -0.15, l: 0.1 };
const RUMP = { f: -0.33, l: 0.055 };
const TAIL = { f: -0.5, l: 0.095 };
/** Half the wingspan, folded mid-beat and fully open. */
const SPAN_FOLDED = 0.3;
const SPAN_OPEN = 0.78;
/** How far behind the centre the wing tip sits, folded and open. */
const TIP_BACK_FOLDED = 0.36;
const TIP_BACK_OPEN = 0.1;
/** Curve handles for the front and back edge of a wing; `share` is a fraction of the span. */
const LEADING = { f: 0.17, share: 0.55 };
const TRAILING = { f: -0.08, share: 0.42 };

// Three "depth" tiers, picked by bird index: far birds are smaller and fainter.
const TIERS = [
  { scale: 0.7, alpha: 0.5 },
  { scale: 1, alpha: 0.75 },
  { scale: 1.3, alpha: 0.95 },
] as const;
/** Below this speed a bird is holding a spot; draw it as a dot, not in flight. */
const PERCHED_SPEED = 14;
/** Dot radius in body lengths; sized so a perched bird covers as much as one in flight. */
const PERCHED_RADIUS = 0.29;
const FULL_TURN = Math.PI * 2;

function lerp(from: number, to: number, amount: number): number {
  return from + (to - from) * amount;
}

function px(p: Pose, f: number, l: number): number {
  return p.x + (p.ux * f - p.uy * l) * p.size;
}

function py(p: Pose, f: number, l: number): number {
  return p.y + (p.uy * f + p.ux * l) * p.size;
}

/** One wing from shoulder out to the tip and back to the hip; `side` is +1 or -1. */
function traceWingOut(ctx: CanvasRenderingContext2D, p: Pose, span: number, tipF: number, side: number): void {
  ctx.lineTo(px(p, SHOULDER.f, side * SHOULDER.l), py(p, SHOULDER.f, side * SHOULDER.l));
  const lead = side * span * LEADING.share;
  ctx.quadraticCurveTo(px(p, LEADING.f, lead), py(p, LEADING.f, lead), px(p, tipF, side * span), py(p, tipF, side * span));
  const trail = side * span * TRAILING.share;
  ctx.quadraticCurveTo(px(p, TRAILING.f, trail), py(p, TRAILING.f, trail), px(p, HIP.f, side * HIP.l), py(p, HIP.f, side * HIP.l));
}

/** The same wing drawn the other way round, hip to tip to shoulder, to close the outline. */
function traceWingBack(ctx: CanvasRenderingContext2D, p: Pose, span: number, tipF: number, side: number): void {
  ctx.lineTo(px(p, HIP.f, side * HIP.l), py(p, HIP.f, side * HIP.l));
  const trail = side * span * TRAILING.share;
  ctx.quadraticCurveTo(px(p, TRAILING.f, trail), py(p, TRAILING.f, trail), px(p, tipF, side * span), py(p, tipF, side * span));
  const lead = side * span * LEADING.share;
  ctx.quadraticCurveTo(px(p, LEADING.f, lead), py(p, LEADING.f, lead), px(p, SHOULDER.f, side * SHOULDER.l), py(p, SHOULDER.f, side * SHOULDER.l));
}

/** Outline of a flying bird; `spread` is how open the wings are, 0 to 1. */
function traceFlying(ctx: CanvasRenderingContext2D, p: Pose, spread: number): void {
  const span = lerp(SPAN_FOLDED, SPAN_OPEN, spread);
  const tipF = -lerp(TIP_BACK_FOLDED, TIP_BACK_OPEN, spread);
  ctx.moveTo(px(p, BEAK_F, 0), py(p, BEAK_F, 0));
  ctx.lineTo(px(p, HEAD.f, HEAD.l), py(p, HEAD.f, HEAD.l));
  traceWingOut(ctx, p, span, tipF, 1);
  ctx.lineTo(px(p, RUMP.f, RUMP.l), py(p, RUMP.f, RUMP.l));
  ctx.lineTo(px(p, TAIL.f, TAIL.l), py(p, TAIL.f, TAIL.l));
  ctx.lineTo(px(p, TAIL.f, -TAIL.l), py(p, TAIL.f, -TAIL.l));
  ctx.lineTo(px(p, RUMP.f, -RUMP.l), py(p, RUMP.f, -RUMP.l));
  traceWingBack(ctx, p, span, tipF, -1);
  ctx.lineTo(px(p, HEAD.f, -HEAD.l), py(p, HEAD.f, -HEAD.l));
  ctx.closePath();
}

function traceBird(ctx: CanvasRenderingContext2D, flock: Flock, i: number, size: number, time: number): void {
  const x = flock.x[i];
  const y = flock.y[i];
  const speed = Math.hypot(flock.vx[i], flock.vy[i]);
  if (speed < PERCHED_SPEED) {
    const r = size * PERCHED_RADIUS;
    ctx.moveTo(x + r, y);
    ctx.arc(x, y, r, 0, FULL_TURN);
    return;
  }
  const pose: Pose = { x, y, ux: flock.vx[i] / speed, uy: flock.vy[i] / speed, size };
  traceFlying(ctx, pose, wingSpread(time, i));
}

export function drawFlock(ctx: CanvasRenderingContext2D, flock: Flock, style: FlockStyle): void {
  const time = style.time ?? Number.NaN;
  ctx.fillStyle = style.color;
  TIERS.forEach((tier, t) => {
    ctx.globalAlpha = tier.alpha;
    ctx.beginPath();
    for (let i = t; i < flock.count; i += TIERS.length) traceBird(ctx, flock, i, style.size * tier.scale, time);
    ctx.fill();
  });
  ctx.globalAlpha = 1;
}
