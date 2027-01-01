// The controls under the flock, as in the GinOS murmuration window: the number of
// birds, the three rules' weights, how many neighbours a bird watches and how fast it
// flies, plus scatter, pause and reset. They appear when the strip is pressed.
import { isTunable } from '../lib/dial/flock-state';
import { polarization } from '../lib/flock/stats';
import type { FlockView } from './flock';

export interface FlockTune {
  /** Tell the controls whether they can be seen, so the live readout only runs while they can. */
  readonly shown: (open: boolean) => void;
}

const COUNT_SELECTOR = '[data-flock-count]';
const PARAM_SELECTOR = '[data-flock-param]';
const ACTION_SELECTOR = '[data-flock-action]';
/** How often the live readouts are refreshed while the controls are open. */
const STATS_MS = 400;
const ORDER_DECIMALS = 2;
/** Outputs show one decimal at most ("1.5", "7", "135"). */
const OUTPUT_PRECISION = 10;

function write(root: HTMLElement, selector: string, text: string): void {
  const node = root.querySelector<HTMLElement>(selector);
  if (node) node.textContent = text;
}

function setOutput(root: HTMLElement, name: string, value: number): void {
  write(root, `[data-out="${name}"]`, String(Math.round(value * OUTPUT_PRECISION) / OUTPUT_PRECISION));
}

/** The number of birds can change without the slider: the strip picks it again when it is resized. */
function syncCount(root: HTMLElement, view: FlockView): void {
  const count = root.querySelector<HTMLInputElement>(COUNT_SELECTOR);
  if (count) count.value = String(view.sim.birds.count);
  setOutput(root, 'count', view.sim.birds.count);
}

/** Bring every control in line with the flock as it is now. */
function syncControls(root: HTMLElement, view: FlockView): void {
  syncCount(root, view);
  root.querySelectorAll<HTMLInputElement>(PARAM_SELECTOR).forEach((input) => {
    const name = input.dataset.flockParam;
    if (!isTunable(name)) return;
    input.value = String(view.sim.rules[name]);
    setOutput(root, name, view.sim.rules[name]);
  });
  write(root, '[data-flock-action="toggle"]', view.held() ? 'play' : 'pause');
}

function onInput(root: HTMLElement, view: FlockView, input: HTMLInputElement): void {
  const value = Number(input.value);
  const name = input.dataset.flockParam;
  if (input.matches(COUNT_SELECTOR)) {
    view.sim.setCount(value);
    setOutput(root, 'count', view.sim.birds.count);
  } else if (isTunable(name)) {
    view.sim.tune(name, value);
    setOutput(root, name, view.sim.rules[name]);
  }
  view.refresh();
}

function onAction(view: FlockView, action: string | undefined): void {
  if (action === 'scatter') {
    // A flock that is standing still cannot scatter: asking for it is asking it to fly.
    view.hold(false);
    view.sim.scatter(performance.now());
  } else if (action === 'toggle') view.hold(!view.held());
  else if (action === 'reset') view.sim.reset();
  view.refresh();
}

export function wireFlockTune(root: HTMLElement, view: FlockView): FlockTune {
  let timer = 0;
  const showLive = (): void => {
    write(root, '[data-stat="order"]', polarization(view.sim.birds).toFixed(ORDER_DECIMALS));
    syncCount(root, view);
  };
  syncControls(root, view);

  root.addEventListener('input', (event) => {
    if (event.target instanceof HTMLInputElement) onInput(root, view, event.target);
  });
  root.addEventListener('click', (event) => {
    const button = event.target instanceof Element ? event.target.closest<HTMLElement>(ACTION_SELECTOR) : null;
    if (!button) return;
    onAction(view, button.dataset.flockAction);
    syncControls(root, view);
  });

  return {
    shown: (open) => {
      if (open && timer === 0) {
        // The flock may have changed since the controls were last seen.
        syncControls(root, view);
        showLive();
        timer = window.setInterval(showLive, STATS_MS);
      } else if (!open && timer !== 0) {
        window.clearInterval(timer);
        timer = 0;
      }
    },
  };
}
