// Starts the FrameWAM post's interactive figures. The figures need the post's data file
// (1.7 MB of measurements and frame lists). A reader at the dial's compressed settings
// never sees the figures, so the data is only fetched once the post's full text is
// unfolded: at once when the page opens at "full text" or "lossless", as on the post's
// original page, and otherwise when the dial is opened that far. The figures' own code
// is the bundle's script (bundle-script.js).
import { startFramewam } from './bundle-script.js';

/** Where the bundle's files are served from (public/assets/framewam/). */
const ASSET_BASE = '/assets/framewam/';
const DATA_URL = `${ASSET_BASE}data/inspector_data.js`;
/** The tables the data file defines, as globals. */
const DATA_GLOBALS = ['FRAMEWAM_INSPECTOR_DATA', 'FRAMEWAM_EXP1_ATTN'] as const;
const POST_SELECTOR = '.dl-post';
const CARD_SELECTOR = '.dl-post .fw .card';
/** The blocks of the post's text; one of them keeps the reader's place while the figures fill in. */
const BLOCK_SELECTOR = '.dl-post .dl-prose > .dz-in > *';
/** The figures that depend on the data file, for the note shown when something goes wrong. */
const DATA_FIGURE_IDS = ['fig3', 'inspectorCard'] as const;
/** Watch for the figures wherever they are on the page, not only near the viewport. */
const WHOLE_PAGE = '1000000px 0px';
/** How far below the top edge to look for what the reader is reading. */
const READING_PROBE_PX = 24;
const ERROR_CLASS = 'fw-error';

/** Runs a classic script from `src`; the data file defines its tables as globals. */
function loadScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = src;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(script);
  });
}

/** Loads the data file and makes sure it defined what the figures read (a cut-off file loads "fine"). */
async function loadData(): Promise<void> {
  await loadScript(DATA_URL);
  const tables = window as unknown as Record<string, unknown>;
  const missing = DATA_GLOBALS.filter((name) => tables[name] === undefined || tables[name] === null);
  if (missing.length > 0) throw new Error(`the data file did not define ${missing.join(' and ')}`);
}

/** Whether an element can be seen: laid out, and not folded away by the dial. */
function isShown(element: Element): boolean {
  return element.getClientRects().length > 0 && getComputedStyle(element).visibility === 'visible';
}

/** Say in the figures that depend on the data what went wrong. */
function report(problem: string, cause: unknown): void {
  const reason = cause instanceof Error ? cause.message : String(cause);
  DATA_FIGURE_IDS.forEach((id) => {
    const figure = document.getElementById(id);
    if (!figure || figure.querySelector(`.${ERROR_CLASS}`)) return;
    const note = document.createElement('p');
    note.className = ERROR_CLASS;
    note.setAttribute('role', 'alert');
    note.textContent = `${problem} (${reason}), so parts of this figure will not respond. Reloading the page may help.`;
    figure.prepend(note);
  });
}

/** What the reader is looking at: the element under the top of the post's column, else the first block in view. */
function readingAnchor(): Element | undefined {
  const column = document.querySelector(POST_SELECTOR)?.getBoundingClientRect();
  const under = column ? document.elementFromPoint(column.left + column.width / 2, READING_PROBE_PX) : null;
  if (under?.closest(POST_SELECTOR)) return under;
  return [...document.querySelectorAll(BLOCK_SELECTOR)].find((block) => isShown(block) && block.getBoundingClientRect().top >= 0);
}

/**
 * Runs `change`, which makes some figures taller (their readouts fill in), and scrolls
 * by however far that moved what the reader was looking at, so they stay where they were.
 */
function keepingPlace(change: () => void): void {
  const anchor = readingAnchor();
  const before = anchor?.getBoundingClientRect().top;
  change();
  if (anchor?.isConnected && before !== undefined) window.scrollBy(0, anchor.getBoundingClientRect().top - before);
}

async function start(): Promise<void> {
  try {
    await loadData();
  } catch (cause) {
    report('This figure’s data did not load', cause);
  }
  try {
    // Without the data the first figure, the reach grids and the video switcher still work.
    keepingPlace(() => startFramewam(ASSET_BASE));
  } catch (cause) {
    report('The figures could not be started', cause);
    throw cause;
  }
}

/** Call once on the post's page. Does nothing on a page without the post's figures. */
export function wireFramewam(): void {
  const cards = [...document.querySelectorAll(CARD_SELECTOR)];
  if (cards.length === 0) return;
  if (!('IntersectionObserver' in window)) {
    void start();
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting && isShown(entry.target))) return;
      observer.disconnect();
      void start();
    },
    { rootMargin: WHOLE_PAGE },
  );
  cards.forEach((card) => observer.observe(card));
}
