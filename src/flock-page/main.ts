// "Murmuration" concept: the flock is the interface. Hover a word and the
// starlings spell it; click and that section opens beside them.
import { FlockRunner, prefersReducedMotion } from '../lib/flock/runner';
import { sampleTextPoints } from '../lib/flock/text-points';
import { parseHash } from '../lib/route';
import { initPapers, showPapers } from '../os/apps/papers';
import { wireEmail } from '../os/email';
import { setTheme, THEME_EVENT } from '../os/theme';

const AREA_PER_BIRD = 1500;
const MIN_BIRDS = 320;
const MAX_BIRDS = 1100;
const FORM_FRACTION = 0.86; // the rest keep flying, so the word feels alive
const INTRO_WORD = 'gin';
const INTRO_MS = 3400;
const HUD_MS = 400;
const FONT = "'Geist Mono', ui-monospace, monospace";

function birdsFor(canvas: HTMLCanvasElement): number {
  return Math.round(Math.min(MAX_BIRDS, Math.max(MIN_BIRDS, (canvas.clientWidth * canvas.clientHeight) / AREA_PER_BIRD)));
}

/** Ask the flock to spell `word` in the open part of the sky (or release it with null). */
function spell(runner: FlockRunner, canvas: HTMLCanvasElement, word: string | null): void {
  if (!word || !runner.running) {
    runner.form(null);
    return;
  }
  const { clientWidth: w, clientHeight: h } = canvas;
  const box = { x: w * 0.1, y: h * 0.16, width: w * 0.8, height: h * 0.5 };
  runner.form(sampleTextPoints(word, box, FONT), FORM_FRACTION);
}

function initSheet(runner: FlockRunner | null, canvas: HTMLCanvasElement): void {
  const sheet = document.getElementById('fp-sheet');
  const title = document.getElementById('fp-sheet-title');
  const body = document.getElementById('fp-sheet-body');
  const links = [...document.querySelectorAll<HTMLAnchorElement>('[data-section]')];
  if (!sheet || !title || !body) return;
  // The page ships with every section visible (for no-JS readers); take over here.
  sheet.hidden = true;
  sheet.classList.add('is-live');

  const show = (id: string | null, arg?: string): void => {
    const link = links.find((l) => l.dataset.section === id);
    sheet.hidden = !link;
    links.forEach((l) => (l === link ? l.setAttribute('aria-current', 'page') : l.removeAttribute('aria-current')));
    body.querySelectorAll<HTMLElement>('[data-app-src]').forEach((section) => (section.hidden = section.dataset.appSrc !== id));
    if (runner) spell(runner, canvas, null);
    if (!link || !id) return;
    sheet.dataset.app = id;
    title.textContent = link.textContent;
    body.scrollTop = 0;
    const papers = body.querySelector<HTMLElement>('[data-papers]');
    if (id === 'papers' && papers) showPapers(papers, arg);
  };
  // Keyboard focus follows: into the sheet when it opens, back to its word when it closes.
  const moveFocus = (id: string | null, from: string | undefined): void => {
    if (id) sheet.focus({ preventScroll: true });
    else links.find((l) => l.dataset.section === from)?.focus();
  };
  const go = (id: string | null, arg?: string): void => {
    const from = sheet.hidden ? undefined : sheet.dataset.app;
    history.replaceState(null, '', id ? `#${id}${arg ? `/${arg}` : ''}` : location.pathname);
    show(id, arg);
    moveFocus(id, from);
  };

  links.forEach((link) => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      go(link.getAttribute('aria-current') ? null : (link.dataset.section ?? null));
    });
    // Spelling the word is a hover treat for pointers; touch goes straight to the section.
    link.addEventListener('pointerenter', (e) => e.pointerType === 'mouse' && sheet.hidden && runner && spell(runner, canvas, link.textContent));
    link.addEventListener('pointerleave', () => runner && spell(runner, canvas, null));
  });
  document.getElementById('fp-sheet-close')?.addEventListener('click', () => go(null));
  window.addEventListener('keydown', (e) => {
    // Escape in the paper search box should clear the box, not close the sheet.
    const typing = (e.target as HTMLElement).closest('input, textarea, select');
    if (e.key === 'Escape' && !typing && !sheet.hidden) go(null);
  });
  // Links inside sections that point at another section ("selected publications →").
  body.addEventListener('click', (e) => {
    const opener = (e.target as HTMLElement).closest<HTMLElement>('[data-open]');
    if (!opener || !links.some((l) => l.dataset.section === opener.dataset.open)) return;
    e.preventDefault();
    go(opener.dataset.open ?? null, opener.dataset.arg);
  });

  const route = parseHash(location.hash);
  show(route?.app ?? null, route?.arg);
}

function initHud(runner: FlockRunner): void {
  const hud = document.getElementById('fp-hud');
  if (!hud) return;
  setInterval(() => {
    const stats = runner.stats();
    hud.textContent = `n=${stats.count} · k=${runner.params.neighbors} · order ${stats.polarization.toFixed(2)}`;
  }, HUD_MS);
}

export function startFlockPage(): void {
  const canvas = document.getElementById('fp-sky') as HTMLCanvasElement | null;
  if (!canvas) return;
  const { emailUser = '', emailDomain = '' } = document.body.dataset;
  wireEmail({ user: emailUser, domain: emailDomain });
  document.querySelectorAll<HTMLElement>('[data-papers]').forEach(initPapers);
  document.getElementById('fp-theme')?.addEventListener('click', () => setTheme('toggle'));

  let runner: FlockRunner | null = null;
  try {
    runner = new FlockRunner(canvas, { count: birdsFor(canvas), birdSize: 6 });
  } catch (cause) {
    console.warn('murmuration unavailable', cause);
  }
  initSheet(runner, canvas);
  if (!runner) return;

  const flock = runner;
  document.addEventListener(THEME_EVENT, () => flock.refreshStyle());
  initHud(flock);
  // A click on open sky startles the flock.
  window.addEventListener('pointerdown', (e) => e.target === document.body || e.target === canvas ? flock.burst() : undefined);
  if (prefersReducedMotion()) return;
  flock.start();
  // Greeting: spell the name once the mono font is ready, then let go.
  const sheetOpen = () => document.getElementById('fp-sheet')?.hidden === false;
  void document.fonts.ready.then(() => {
    if (sheetOpen()) return;
    spell(flock, canvas, INTRO_WORD);
    setTimeout(() => !sheetOpen() && spell(flock, canvas, null), INTRO_MS);
  });
}
