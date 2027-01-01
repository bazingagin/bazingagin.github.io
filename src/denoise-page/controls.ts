// The sampler's controls: the timestep slider, the resample buttons and the readouts.
import { formatSeed } from '../lib/denoise/rng';
import { clampT, formatT, T_MAX } from '../lib/denoise/schedule';
import type { DenoiseEngine, Frame } from './engine';

/** After the visitor lets go of the slider, the page waits this long and then resolves by itself. */
const RESUME_DELAY_MS = 900;
const DONE_ATTRIBUTE = 'data-dn-done';

function setText(element: HTMLElement | null, text: string): void {
  if (element && element.textContent !== text) element.textContent = text;
}

function describeT(t: number): string {
  if (t === 0) return 't = 0, clean';
  return t === T_MAX ? `t = ${t}, pure noise` : `t = ${t}`;
}

/** Returns the function that shows a frame: timestep, slider position, seed, and each expert's progress. */
export function createReadouts(): (frame: Frame) => void {
  const readout = document.getElementById('dn-t-out');
  const slider = document.querySelector<HTMLInputElement>('#dn-t');
  const seed = document.getElementById('dn-seed');
  const meters = [...document.querySelectorAll<HTMLElement>('[data-dn-meter]')];
  return (frame) => {
    const t = clampT(frame.t);
    setText(readout, formatT(t));
    setText(seed, formatSeed(frame.seed));
    if (slider) {
      // The slider runs left (noise) to right (clean), so its value is the number of steps taken.
      const value = String(T_MAX - t);
      if (slider.value !== value) slider.value = value;
      // While a run is in progress, announce where it is heading once instead of every frame.
      const spoken = describeT(frame.running ? 0 : t);
      if (slider.getAttribute('aria-valuetext') !== spoken) slider.setAttribute('aria-valuetext', spoken);
    }
    meters.forEach((meter) => {
      const mean = frame.meters[meter.dataset.dnMeter ?? ''] ?? T_MAX;
      setText(meter, formatT(mean));
      meter.closest('a')?.toggleAttribute(DONE_ATTRIBUTE, mean === 0);
    });
  };
}

function wireSlider(engine: DenoiseEngine, slider: HTMLInputElement): () => void {
  let resumeTimer = 0;
  const cancelResume = (): void => {
    window.clearTimeout(resumeTimer);
    resumeTimer = 0;
  };
  const resumeSoon = (): void => {
    cancelResume();
    resumeTimer = window.setTimeout(() => engine.run(), RESUME_DELAY_MS);
  };
  slider.addEventListener('pointerdown', (down) => {
    // Only the primary button (or a touch) takes hold; a right-click opens the menu and changes nothing.
    if (down.button !== 0) return;
    cancelResume();
    engine.hold();
    // A press that never moves the thumb fires no "change", so also resume when this pointer lifts.
    const onRelease = (up: PointerEvent): void => {
      if (up.pointerId !== down.pointerId) return;
      window.removeEventListener('pointerup', onRelease);
      window.removeEventListener('pointercancel', onRelease);
      resumeSoon();
    };
    window.addEventListener('pointerup', onRelease);
    window.addEventListener('pointercancel', onRelease);
  });
  slider.addEventListener('input', () => {
    cancelResume();
    engine.scrub(T_MAX - Number(slider.value));
  });
  slider.addEventListener('change', resumeSoon);
  return cancelResume;
}

export function wireControls(engine: DenoiseEngine): void {
  const slider = document.querySelector<HTMLInputElement>('#dn-t');
  const cancelResume = slider ? wireSlider(engine, slider) : (): void => undefined;
  document.getElementById('dn-resample')?.addEventListener('click', () => {
    cancelResume();
    engine.resample();
  });
  document.querySelectorAll<HTMLElement>('[data-dn-resample]').forEach((button) => {
    button.addEventListener('click', () => engine.resampleExpert(button.dataset.dnResample ?? ''));
  });
}
