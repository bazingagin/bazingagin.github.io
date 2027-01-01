// "Denoise" concept: the page starts as noise and resolves into the content.
// The content itself is plain HTML that works without this script; here we only add the
// sampler (unless the visitor prefers reduced motion) and the small behaviours the
// content needs anyway: the email link, paper filters and toggles, the theme switch.
import { parsePinnedT, T_MAX } from '../lib/denoise/schedule';
import { initPapers, showPapers } from '../os/apps/papers';
import { wireEmail } from '../os/email';
import { setTheme, THEME_EVENT } from '../os/theme';
import { createReadouts, wireControls } from './controls';
import { DenoiseEngine } from './engine';
import { readScene } from './scene';

const PENDING_CLASS = 'dn-pending';
const LIVE_CLASS = 'dn-live';
const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';
const SEED_RANGE = 2 ** 32;

const PAPERS_SELECTOR = '[data-papers]';

function wireContent(): void {
  const { emailUser = '', emailDomain = '' } = document.body.dataset;
  wireEmail({ user: emailUser, domain: emailDomain });
  document.getElementById('dn-theme')?.addEventListener('click', () => setTheme('toggle'));
  const papers = document.querySelector<HTMLElement>(PAPERS_SELECTOR);
  if (!papers) return;
  initPapers(papers);
  // Links to "the selected papers" or to one paper: set the list up before the browser scrolls to it.
  document.querySelectorAll<HTMLElement>('[data-dn-papers]').forEach((link) => {
    link.addEventListener('click', () => showPapers(papers, link.dataset.dnPapers));
  });
}

function whenVisible(action: () => void): void {
  if (document.visibilityState === 'visible') {
    action();
    return;
  }
  document.addEventListener('visibilitychange', function onChange() {
    if (document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', onChange);
    action();
  });
}

function startSampler(root: HTMLElement): void {
  // "Pending" was set before first paint; if it is gone, the page has already been shown
  // clean (the script arrived late), so start quietly instead of flashing back to noise.
  const fresh = root.classList.contains(PENDING_CLASS);
  const pinned = parsePinnedT(location.search);
  const engine = new DenoiseEngine({
    scene: readScene(),
    seed: Math.floor(Math.random() * SEED_RANGE),
    startT: pinned ?? (fresh ? T_MAX : 0),
    revealed: pinned !== null || !fresh,
    onFrame: createReadouts(),
  });
  root.classList.add(LIVE_CLASS);
  wireControls(engine);
  if (!engine.hasGrain) console.warn('denoise: this browser cannot draw the grain, so regions fade in without it');
  document.addEventListener(THEME_EVENT, () => engine.repaintTiles());
  // Filtering the paper list takes regions off the page; show the experts' progress again.
  const papers = document.querySelector<HTMLElement>(PAPERS_SELECTOR);
  ['click', 'input'].forEach((type) => papers?.addEventListener(type, () => engine.refresh()));
  window.matchMedia(REDUCED_MOTION_QUERY).addEventListener('change', (event) => {
    if (!event.matches) return;
    engine.stop();
    root.classList.remove(LIVE_CLASS);
  });
  if (fresh && pinned === null) whenVisible(() => engine.run());
}

/** Run one part of the start-up; a failure is reported and never keeps the content hidden. */
function attempt(what: string, action: () => void): boolean {
  try {
    action();
    return true;
  } catch (cause) {
    console.warn(`denoise: ${what} could not start`, cause);
    return false;
  }
}

export function startDenoisePage(): void {
  const root = document.documentElement;
  attempt('the page controls', wireContent);
  const reducedMotion = window.matchMedia(REDUCED_MOTION_QUERY).matches;
  // The page is complete without the effect, so a sampler that fails just leaves it clean.
  if (!reducedMotion && !attempt('the sampler', () => startSampler(root))) root.classList.remove(LIVE_CLASS);
  root.classList.remove(PENDING_CLASS);
}
