// Builds the DOM for one window: title bar with its three buttons, body, resize corner.
import { h } from './dom';

export interface WindowSpec {
  readonly id: string;
  /** App the window belongs to (decides its colour). */
  readonly app: string;
  readonly title: string;
  readonly content: HTMLElement;
  /** Preferred size. */
  readonly width: number;
  readonly height: number;
  /** A reading window: it takes the main spot and may grow. Utilities keep their size. */
  readonly grow: boolean;
  /** Where `content` goes back to when the window closes; omit to throw it away. */
  readonly home?: HTMLElement;
  /** What takes the keyboard when the window is handed it (the terminal's prompt); omit for the window itself. */
  readonly focus?: () => HTMLElement | null;
}

export interface Frame {
  readonly el: HTMLElement;
  readonly bar: HTMLElement;
  readonly grip: HTMLElement;
  readonly close: HTMLButtonElement;
  readonly min: HTMLButtonElement;
  readonly max: HTMLButtonElement;
}

function button(cls: string, label: string): HTMLButtonElement {
  return h('button', { class: `win-btn ${cls}`, type: 'button', 'aria-label': label, title: label });
}

/** The id of the window `el` sits in, or null if it is not inside a window. */
export function windowIdOf(el: Element | null): string | null {
  return el?.closest<HTMLElement>('.win')?.dataset.win ?? null;
}

export function buildFrame(spec: WindowSpec): Frame {
  const close = button('win-close', 'Close');
  const min = button('win-min', 'Minimise');
  const max = button('win-max', 'Zoom');
  const bar = h('header', { class: 'win-bar' }, [h('div', { class: 'win-controls' }, [close, min, max]), h('span', { class: 'win-title' }, [spec.title])]);
  const grip = h('span', { class: 'win-resize', 'aria-hidden': 'true' });
  const el = h('section', { class: 'win', role: 'dialog', 'aria-label': spec.title, 'data-win': spec.id, tabindex: '-1' }, [bar, h('div', { class: 'win-body' }, [spec.content]), grip]);
  const colour = spec.app === 'post' ? 'blog' : spec.app;
  el.style.setProperty('--win-accent', `var(--c-${colour})`);
  el.style.setProperty('--win-accent-fg', `var(--c-${colour}-fg)`);
  return { el, bar, grip, close, min, max };
}
