// Reads the page the way the dial sees it: which text is on screen at a given level.
// Visibility comes from the gates' data-l lists, not from computed styles, so the
// answer is right even in the middle of an open/close animation, and for any level.
import { isShownAt } from '../lib/dial/levels';
import { buildVisibleText, type TextToken, type VisibleText } from '../lib/dial/visible-text';

export interface Snapshot {
  readonly visible: VisibleText;
  /** The text node behind each token of `visible` (null for a break between blocks). */
  readonly nodes: readonly (Text | null)[];
}

interface Piece {
  readonly token: TextToken;
  readonly node: Text | null;
}

/** Elements that start and end a line of their own. */
const BLOCK_TAGS: ReadonlySet<string> = new Set([
  'ARTICLE', 'BLOCKQUOTE', 'BR', 'DD', 'DETAILS', 'DIV', 'DL', 'DT', 'FIGCAPTION', 'FIGURE', 'FOOTER', 'H1', 'H2', 'H3', 'H4',
  'H5', 'H6', 'HEADER', 'HR', 'LI', 'MAIN', 'OL', 'P', 'PRE', 'SECTION', 'SUMMARY', 'TABLE', 'TR', 'UL',
]);
const UNSEEN_TAGS: ReadonlySet<string> = new Set(['NOSCRIPT', 'SCRIPT', 'STYLE', 'TEMPLATE']);
const GATE_CLASS = 'dz';
/** On a block that is on the page but is not its text (the flock and its note). */
const SKIP_ATTRIBUTE = 'data-dial-skip';
/** KaTeX writes every formula twice: once to be seen, once (this one) for screen readers only. */
const SPOKEN_MATH_CLASS = 'katex-mathml';
const BREAK: Piece = { token: { kind: 'break' }, node: null };

function isUnseen(element: Element, level: number): boolean {
  if (UNSEEN_TAGS.has(element.tagName) || element.hasAttribute('hidden') || element.hasAttribute(SKIP_ATTRIBUTE)) return true;
  if (element.classList.contains(SPOKEN_MATH_CLASS)) return true;
  if (element.classList.contains(GATE_CLASS) && !isShownAt(element.getAttribute('data-l'), level)) return true;
  // Inside a closed <details> only the <summary> is on screen.
  const parent = element.parentElement;
  return parent instanceof HTMLDetailsElement && !parent.open && element.tagName !== 'SUMMARY';
}

function piecesOf(node: Node, level: number): Piece[] {
  if (node instanceof Text) return [{ token: { kind: 'text', value: node.data }, node }];
  if (!(node instanceof Element) || isUnseen(node, level)) return [];
  const inner = [...node.childNodes].flatMap((child) => piecesOf(child, level));
  return BLOCK_TAGS.has(node.tagName) ? [BREAK, ...inner, BREAK] : inner;
}

/** The text under `root` that is on screen when the dial is at `level`. */
export function snapshot(root: Element, level: number): Snapshot {
  const pieces = piecesOf(root, level);
  return { visible: buildVisibleText(pieces.map((piece) => piece.token)), nodes: pieces.map((piece) => piece.node) };
}

/** Whether `element` is on screen at `level`: every gate around it is open. */
export function isOnScreenAt(element: Element, level: number): boolean {
  let gate = element.closest(`.${GATE_CLASS}`);
  while (gate) {
    if (!isShownAt(gate.getAttribute('data-l'), level)) return false;
    gate = gate.parentElement?.closest(`.${GATE_CLASS}`) ?? null;
  }
  return true;
}
