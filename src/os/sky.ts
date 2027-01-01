// The starlings behind the desktop.
import { DEFAULT_PARAMS } from '../lib/flock/params';
import { FlockRunner, prefersReducedMotion } from '../lib/flock/runner';
import { store } from './dom';
import { THEME_EVENT } from './theme';

const KEY = 'ginos-flock';
const AREA_PER_BIRD = 3600; // px² of screen per bird
const MIN_BIRDS = 110;
const MAX_BIRDS = 420;

export interface Sky {
  readonly runner: FlockRunner;
  readonly defaultCount: number;
  isOn(): boolean;
  setOn(on: boolean): void;
  reset(): void;
}

function birdsFor(canvas: HTMLCanvasElement): number {
  const area = canvas.clientWidth * canvas.clientHeight;
  return Math.round(Math.min(MAX_BIRDS, Math.max(MIN_BIRDS, area / AREA_PER_BIRD)));
}

/** Start the flock on `canvas`; returns null if the browser cannot draw it. */
export function startSky(canvas: HTMLCanvasElement): Sky | null {
  let runner: FlockRunner;
  const defaultCount = birdsFor(canvas);
  try {
    runner = new FlockRunner(canvas, { count: defaultCount });
  } catch (cause) {
    console.warn('GinOS: starlings unavailable', cause);
    canvas.hidden = true;
    return null;
  }

  const sky: Sky = {
    runner,
    defaultCount,
    isOn: () => !canvas.hidden,
    setOn(on) {
      canvas.hidden = !on;
      store.set(KEY, on ? 'on' : 'off');
      if (on) runner.start();
      else runner.stop();
    },
    reset() {
      runner.params = DEFAULT_PARAMS;
      runner.setCount(defaultCount);
    },
  };

  document.addEventListener(THEME_EVENT, () => runner.refreshStyle());
  if (store.get(KEY) === 'off') canvas.hidden = true;
  // With reduced motion the flock is drawn once and stays still until asked to play.
  else if (!prefersReducedMotion()) runner.start();
  return sky;
}
