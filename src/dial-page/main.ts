// "Compression dial" page. The content is already in the HTML; this wires the one
// control to it and keeps the URL, the margin numbers and the x-ray in step.
import { DEFAULT_LEVEL, LEVELS, MAX_LEVEL, levelHash, pathBetween } from '../lib/dial/levels';
import { formatBytesShort, utf8Length } from '../lib/dial/stats';
import { wireEmail } from '../os/email';
import { setTheme, THEME_EVENT } from '../os/theme';
import { snapshot } from './collect';
import { createDial, type Dial } from './dial';
import { byId } from './dom';
import { createFlockView, type FlockView } from './flock';
import { wireFlockNote } from './flock-note';
import { wireFlockTune } from './flock-tune';
import { createPlaceHolder } from './hold';
import { createMeter } from './meter';
import { createStepIn } from './step-in';
import { createXray } from './xray';

/** Links to another page on the dial: they arrive there at the setting the reader is at now. */
const CARRY_SELECTOR = 'a[data-carry-level]';
const FLOCK_ID = 'dl-flock';

/** Time for the single line to be read before the page opens up. */
const INTRO_DELAY_MS = 650;
const INTRO_STEP_MS = 400;

interface Intro {
  readonly play: (dial: Dial, input: HTMLInputElement) => void;
  /** Call it off: the visitor has taken the dial. Harmless when nothing is playing. */
  readonly cancel: () => void;
}

/** First visit without a level in the URL: open the dial from one line to its resting level. */
function createIntro(): Intro {
  let timers: readonly number[] = [];
  const cancel = (): void => {
    timers.forEach((timer) => window.clearTimeout(timer));
    timers = [];
  };
  const play = (dial: Dial, input: HTMLInputElement): void => {
    timers = pathBetween(dial.level(), DEFAULT_LEVEL).map((level, index) =>
      window.setTimeout(() => dial.set(level, 'intro'), INTRO_DELAY_MS + index * INTRO_STEP_MS),
    );
    // The moment the visitor moves the dial, by any means, or follows a level link, it is theirs.
    // (`input` fires for their changes only, not for the ones made here.)
    (['pointerdown', 'keydown', 'input'] as const).forEach((type) => input.addEventListener(type, cancel, { once: true }));
    window.addEventListener('hashchange', cancel, { once: true });
  };
  return { play, cancel };
}

/** The margin's live parts; returns the function that brings them up to date for a level. */
function wireMargin(content: HTMLElement): (level: number) => void {
  const meter = createMeter({
    raw: byId('dl-raw', HTMLElement),
    gzip: byId('dl-gzip', HTMLElement),
    ratio: byId('dl-ratio', HTMLElement),
    ncd: byId('dl-ncd', HTMLElement),
    bar: byId('dl-bar', HTMLElement),
    fill: byId('dl-bar-fill', HTMLElement),
    note: byId('dl-saving', HTMLElement),
  });
  const xray = createXray({
    box: byId('dl-xray-box', HTMLElement),
    toggle: byId('dl-xray', HTMLInputElement),
    info: byId('dl-xray-info', HTMLElement),
    content,
  });
  const sizes = [...document.querySelectorAll<HTMLElement>('[data-size]')];
  return (level) => {
    // What each setting of the dial shows right now (an opened BibTeX block counts).
    const shots = LEVELS.map((_, each) => snapshot(content, each));
    sizes.forEach((cell) => {
      const shot = shots[Number(cell.dataset.size)];
      if (shot) cell.textContent = formatBytesShort(utf8Length(shot.visible.text));
    });
    meter.show(shots[level].visible.text, shots[MAX_LEVEL].visible.text);
    xray.update(shots[level]);
  };
}

function carryLevel(level: number): void {
  document.querySelectorAll<HTMLAnchorElement>(CARRY_SELECTOR).forEach((link) => {
    link.hash = levelHash(level);
  });
}

/** The starlings, on the pages that have them. They are an ornament: if they cannot fly, the page goes on without. */
function wireFlock(): FlockView | null {
  const box = document.getElementById(FLOCK_ID);
  if (!box) return null;
  try {
    const view = createFlockView(byId('dl-flock-sky', HTMLCanvasElement));
    const note = { note: byId('dl-flock-note', HTMLElement), size: byId('dl-flock-size', HTMLElement) };
    const tune = wireFlockTune(byId('dl-flock-tune', HTMLElement), view);
    wireFlockNote({ box, button: byId('dl-flock-button', HTMLButtonElement), ...note }, view, tune.shown);
    document.addEventListener(THEME_EVENT, view.repaint);
    return view;
  } catch (cause) {
    // Take the empty strip away, and leave the reason where it can be found.
    box.hidden = true;
    box.dataset.error = cause instanceof Error ? cause.message : String(cause);
    return null;
  }
}

export function startDialPage(): void {
  const root = document.documentElement;
  const content = byId('dl-content', HTMLElement);
  const input = byId('dl-range', HTMLInputElement);
  // Before anything is measured: this puts the real address into the page text.
  const { emailUser = '', emailDomain = '' } = document.body.dataset;
  wireEmail({ user: emailUser, domain: emailDomain });
  byId('dl-theme', HTMLButtonElement).addEventListener('click', () => setTheme('toggle'));

  const refresh = wireMargin(content);
  const flock = wireFlock();
  const place = createPlaceHolder(content);
  const intro = createIntro();
  // A click on a row that has more to show: the dial goes there and the row stays put.
  const steps = createStepIn(content, (level, row) => {
    intro.cancel();
    place.keeping(row, () => dial.set(level, 'page'));
  });
  const bringUpToDate = (level: number): void => {
    refresh(level);
    steps.show(level);
    carryLevel(level);
  };
  const beforeChange = (from: number, to: number): void => {
    place.hold(from, to);
    // The dial is compressing: the flock gets squeezed too, for all the good it does.
    if (to < from) flock?.squeeze();
  };
  const dial = createDial(
    {
      root,
      input,
      keeps: byId('dl-level-keeps', HTMLElement),
      stops: [...document.querySelectorAll<HTMLAnchorElement>('[data-stop]')],
    },
    { before: beforeChange, after: bringUpToDate, reveal: place.bringToTop },
  );
  bringUpToDate(dial.level());
  // Opening a BibTeX block changes what is on screen. `toggle` does not bubble, hence capture.
  content.addEventListener('toggle', () => refresh(dial.level()), true);

  // Set by the inline script in the page head when the URL has no hash
  // (and the visitor has not asked for reduced motion).
  if (root.dataset.intro === undefined) return;
  delete root.dataset.intro;
  intro.play(dial, input);
}
