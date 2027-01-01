// Reading on by clicking. A row that has more to show at a looser setting of the dial
// (the name at the top, a section heading, a paper, a project) takes the dial there
// when it is clicked. The row's link is a real link to that level's hash while there
// is more to open, so the keyboard and "open in new tab" work; once the row is fully
// open the link goes back to wherever the markup pointed it (a paper's own page).
//
// Markup: [data-step] around the row, [data-step-head] on the part that is clicked,
// [data-step-link] on the <a> inside it. The stylesheet draws the "+" from data-more.
import { LEVELS, levelHash } from '../lib/dial/levels';
import { isPlainClick, nextStep, stepHint } from '../lib/dial/steps';

const ROW_SELECTOR = '[data-step]';
const HEAD_SELECTOR = '[data-step-head]';
const LINK_SELECTOR = '[data-step-link]';
const GATE_SELECTOR = '.dz';
/** On <html> while the script is in charge; taken away if it fails (see dial.astro). */
const SCRIPTED_CLASS = 'js';
/** Things in a row that already do something of their own when clicked. */
const CONTROL_SELECTOR = 'a, button, input, label, select, summary, textarea';
/** What differs between a link that opens the dial and the link as written in the page. */
const LINK_ATTRIBUTES = ['href', 'target', 'rel', 'title'] as const;

type LinkAttributes = Readonly<Record<(typeof LINK_ATTRIBUTES)[number], string | null>>;

interface Row {
  readonly block: HTMLElement;
  readonly head: HTMLElement;
  readonly link: HTMLAnchorElement | null;
  /** The data-l list of every gate in the row. */
  readonly gates: readonly string[];
  /** The link as the page wrote it, for when the row has nothing more to open. */
  readonly rest: LinkAttributes;
}

export interface StepIn {
  /** Bring the rows up to date with the dial: which can still open, and to where. */
  readonly show: (level: number) => void;
}

function attributesOf(link: HTMLAnchorElement | null): LinkAttributes {
  return {
    href: link?.getAttribute('href') ?? null,
    target: link?.getAttribute('target') ?? null,
    rel: link?.getAttribute('rel') ?? null,
    title: link?.getAttribute('title') ?? null,
  };
}

function readRow(block: HTMLElement): Row {
  const head = block.querySelector<HTMLElement>(HEAD_SELECTOR);
  if (!head) throw new Error('step-in: a [data-step] block has no [data-step-head]');
  const link = head.querySelector<HTMLAnchorElement>(LINK_SELECTOR);
  const gates = [...(block.matches(GATE_SELECTOR) ? [block] : []), ...block.querySelectorAll(GATE_SELECTOR)];
  return { block, head, link, gates: gates.map((gate) => gate.getAttribute('data-l') ?? ''), rest: attributesOf(link) };
}

function pointLink(link: HTMLAnchorElement, attributes: LinkAttributes): void {
  const focused = document.activeElement === link;
  LINK_ATTRIBUTES.forEach((name) => {
    const value = attributes[name];
    if (value === null) link.removeAttribute(name);
    else link.setAttribute(name, value);
  });
  if (attributes.href !== null) link.removeAttribute('tabindex');
  else if (focused) {
    // A link without an address cannot hold focus: keep the keyboard's place in the page.
    link.tabIndex = -1;
    link.focus({ preventScroll: true });
  }
}

function paintRow(row: Row, level: number): void {
  const next = nextStep(row.gates, level);
  if (next === null) delete row.block.dataset.more;
  else row.block.dataset.more = LEVELS[next].id;
  if (!row.link) return;
  pointLink(row.link, next === null ? row.rest : { href: levelHash(next), target: null, rel: null, title: stepHint(next) });
}

/** The visitor has just dragged out a selection: that was not a click on the row. */
function isSelecting(): boolean {
  const selection = window.getSelection();
  return selection !== null && !selection.isCollapsed;
}

/**
 * Wires every row under `root`. `open` is called with the level to go to and the row
 * that was clicked (so the page can keep that row where it is).
 */
export function createStepIn(root: HTMLElement, open: (level: number, row: HTMLElement) => void): StepIn {
  const rows = [...root.querySelectorAll<HTMLElement>(ROW_SELECTOR)].map(readRow);
  const byHead = new Map(rows.map((row) => [row.head, row] as const));
  let shown = 0;

  root.addEventListener('click', (event) => {
    // If the script failed, the page is the plain lossless one: its links are just links.
    if (!document.documentElement.classList.contains(SCRIPTED_CLASS)) return;
    if (event.defaultPrevented || !isPlainClick(event) || !(event.target instanceof Element)) return;
    const head = event.target.closest<HTMLElement>(HEAD_SELECTOR);
    const row = head ? byHead.get(head) : undefined;
    if (!row) return;
    const control = event.target.closest(CONTROL_SELECTOR);
    const onRowLink = control !== null && control === row.link;
    if (event.detail > 1) {
      // The second click of a double-click: the first has been acted on already, and the
      // link under the pointer may by now lead somewhere else (out to the paper).
      if (onRowLink) event.preventDefault();
      return;
    }
    const next = nextStep(row.gates, shown);
    if (next === null) return;
    if (control ? !onRowLink : isSelecting()) return;
    event.preventDefault();
    open(next, row.block);
  });

  return {
    show: (level) => {
      shown = level;
      rows.forEach((row) => paintRow(row, level));
    },
  };
}
