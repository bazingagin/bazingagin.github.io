// Which character of which text node is under a point on screen.

export interface TextHit {
  readonly node: Text;
  /** Index of the character inside the node's text. */
  readonly offset: number;
}

interface Caret {
  readonly node: Node;
  readonly offset: number;
}

/** The two ways browsers answer "where would the caret go?": the standard one, and WebKit's older one. */
interface CaretLookup {
  readonly caretPositionFromPoint?: (x: number, y: number) => { readonly offsetNode: Node; readonly offset: number } | null;
  readonly caretRangeFromPoint?: (x: number, y: number) => Range | null;
}

function caretAt(x: number, y: number): Caret | null {
  const lookup: CaretLookup = document as unknown as CaretLookup;
  if (lookup.caretPositionFromPoint) {
    const position = lookup.caretPositionFromPoint.call(document, x, y);
    return position ? { node: position.offsetNode, offset: position.offset } : null;
  }
  const range = lookup.caretRangeFromPoint?.call(document, x, y) ?? null;
  return range ? { node: range.startContainer, offset: range.startOffset } : null;
}

function coversPoint(node: Text, offset: number, x: number, y: number): boolean {
  if (offset < 0 || offset >= node.length) return false;
  const range = document.createRange();
  range.setStart(node, offset);
  range.setEnd(node, offset + 1);
  return [...range.getClientRects()].some((box) => x >= box.left && x <= box.right && y >= box.top && y <= box.bottom);
}

/**
 * The character drawn at (x, y), or null when the point is not on text. A caret sits
 * between two characters, so both neighbours are checked against the point itself.
 */
export function charUnderPoint(x: number, y: number): TextHit | null {
  const caret = caretAt(x, y);
  if (!caret || !(caret.node instanceof Text)) return null;
  const node = caret.node;
  const offset = [caret.offset, caret.offset - 1].find((candidate) => coversPoint(node, candidate, x, y));
  return offset === undefined ? null : { node, offset };
}
