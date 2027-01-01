// Murmuration window: sliders and readouts for the background flock.
import { withParam, type TunableParam } from '../../lib/flock/params';
import type { Sky } from '../sky';

const STATS_MS = 400;

function syncControls(root: HTMLElement, sky: Sky): void {
  const count = root.querySelector<HTMLInputElement>('[data-flock-count]');
  if (count) count.value = String(sky.runner.count);
  setOutput(root, 'count', sky.runner.count);
  root.querySelectorAll<HTMLInputElement>('[data-flock-param]').forEach((input) => {
    const name = input.dataset.flockParam as TunableParam;
    input.value = String(sky.runner.params[name]);
    setOutput(root, name, sky.runner.params[name]);
  });
  const toggle = root.querySelector<HTMLElement>('[data-flock-action="toggle"]');
  if (toggle) toggle.textContent = sky.runner.running ? 'pause' : 'play';
}

function setOutput(root: HTMLElement, name: string, value: number): void {
  const out = root.querySelector<HTMLElement>(`[data-out="${name}"]`);
  if (out) out.textContent = String(Math.round(value * 10) / 10);
}

function showStats(root: HTMLElement, sky: Sky | null): void {
  const stats = sky?.runner.stats();
  const write = (name: string, text: string) => {
    const node = root.querySelector<HTMLElement>(`[data-stat="${name}"]`);
    if (node) node.textContent = text;
  };
  write('count', stats ? String(stats.count) : '0');
  write('order', stats ? stats.polarization.toFixed(2) : '–');
  write('fps', stats?.running ? String(Math.round(stats.fps)) : '–');
}

export function initFlockPanel(root: HTMLElement, sky: Sky | null): void {
  if (!sky) {
    root.querySelectorAll<HTMLInputElement | HTMLButtonElement>('input, button').forEach((control) => (control.disabled = true));
    showStats(root, null);
    return;
  }
  syncControls(root, sky);

  root.addEventListener('input', (e) => {
    const input = e.target as HTMLInputElement;
    const value = Number(input.value);
    if (input.matches('[data-flock-count]')) {
      sky.runner.setCount(value);
      setOutput(root, 'count', value);
    } else if (input.dataset.flockParam) {
      const name = input.dataset.flockParam as TunableParam;
      sky.runner.params = withParam(sky.runner.params, name, value);
      setOutput(root, name, sky.runner.params[name]);
    }
  });

  root.addEventListener('click', (e) => {
    const action = (e.target as HTMLElement).closest<HTMLElement>('[data-flock-action]')?.dataset.flockAction;
    if (action === 'scatter') sky.runner.burst();
    else if (action === 'reset') sky.reset();
    else if (action === 'toggle') {
      if (!sky.isOn()) sky.setOn(true);
      else if (sky.runner.running) sky.runner.stop();
      else sky.runner.start();
    }
    if (action) syncControls(root, sky);
  });

  // Only refresh the readouts while the panel is actually on screen.
  setInterval(() => root.isConnected && root.offsetParent !== null && showStats(root, sky), STATS_MS);
}
