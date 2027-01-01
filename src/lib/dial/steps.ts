// Reading on by clicking. A row of the page (a section, a paper, the bio) is made of
// gates that open at different settings of the dial. Clicking the row takes the dial
// to the nearest looser setting at which the row itself shows something new.
import { LEVELS, isLevel } from './levels';

/**
 * The levels at which a block with this `data-l` list comes into view: every level it
 * lists whose tighter neighbour it does not. "2 3 4" opens at 2; "1 3 4" at 1 and 3.
 */
export function opensAt(levels: string): number[] {
  const shown = new Set(
    levels
      .split(' ')
      .filter((part) => part !== '')
      .map(Number)
      .filter(isLevel),
  );
  return [...shown].filter((level) => !shown.has(level - 1)).sort((a, b) => a - b);
}

/**
 * Where a click on a row leads: the nearest level above `current` at which one of the
 * row's gates opens, or null when the row has nothing more to show.
 */
export function nextStep(gates: readonly string[], current: number): number | null {
  const ahead = gates.flatMap(opensAt).filter((level) => level > current);
  return ahead.length > 0 ? Math.min(...ahead) : null;
}

/** Tooltip for a row that can be opened, e.g. "more at “full text”". */
export function stepHint(level: number): string {
  if (!isLevel(level)) throw new RangeError(`stepHint: ${level} is not a dial level`);
  return `more at “${LEVELS[level].label}”`;
}

/** The parts of a mouse event that say whether the browser has plans of its own for it. */
export interface ClickKeys {
  readonly button: number;
  readonly metaKey: boolean;
  readonly ctrlKey: boolean;
  readonly shiftKey: boolean;
  readonly altKey: boolean;
}

/** A primary click with no modifier: anything else (new tab, new window, save) is the browser's. */
export function isPlainClick(click: ClickKeys): boolean {
  return click.button === 0 && !click.metaKey && !click.ctrlKey && !click.shiftKey && !click.altKey;
}
