// Terminal window. All command logic lives in lib/shell (pure, tested); this file
// is only the screen and keyboard, plus the effects that need a browser.
import { measureNcd } from '../lib/shell/ncd';
import { complete, initialState, runLine } from '../lib/shell/run';
import type { Effect, Line, ShellEnv, ShellState } from '../lib/shell/types';
import { displayPath } from '../lib/shell/vfs';
import { h } from './dom';

type FlockEffect = Extract<Effect, { type: 'flock' }>;

export interface TerminalHooks {
  open(app: string, arg?: string): void;
  theme(value: 'light' | 'dark' | 'toggle'): string;
  flock(action: FlockEffect['action'], value?: number): string;
  reboot(): void;
  exit(): void;
}

async function gzipSize(text: string): Promise<number> {
  if (typeof CompressionStream === 'undefined') throw new Error('this browser has no built-in gzip');
  const stream = new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'));
  return (await new Response(stream).arrayBuffer()).byteLength;
}

const line = (text: string, tone: Line['tone'] = 'plain'): Line => ({ text, tone });

async function ncdLines(pairs: ReadonlyArray<readonly [string, string]>): Promise<Line[]> {
  const reports = await Promise.all(pairs.map(([a, b]) => measureNcd(a, b, gzipSize)));
  const isExample = pairs.length === 2;
  const lines = reports.map((r, i) => {
    const name = isExample ? `NCD(x1, x${i + 2})` : 'NCD';
    return line(`${name} = ${r.distance.toFixed(4)}   C(a)=${r.cx}  C(b)=${r.cy}  C(a b)=${r.cxy} bytes`);
  });
  if (!isExample) return [...lines, line('smaller = more alike. try your own: ncd "text a" "text b"', 'dim')];
  const closer = reports[0].distance < reports[1].distance ? 'x2' : 'x3';
  return [...lines, line(`gzip puts x1 closer to ${closer} — no training, no parameters.`, 'accent')];
}

async function gzipLines(label: string, text: string): Promise<Line[]> {
  const raw = new TextEncoder().encode(text).length;
  const packed = await gzipSize(text);
  const ratio = raw === 0 ? 0 : (packed / raw) * 100;
  return [line(`${label}: ${raw} → ${packed} bytes (${ratio.toFixed(1)}% of original)`)];
}

class Terminal {
  readonly root: HTMLElement;
  private readonly out = h('div', { class: 'term-out', role: 'log', 'aria-live': 'polite' });
  private readonly prompt = h('span', { class: 'term-prompt' });
  private readonly input = h('input', { class: 'term-input', type: 'text', 'aria-label': 'Terminal input', autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false' });
  private state: ShellState = initialState();
  /** How far back in history the arrow keys have gone. */
  private recall = 0;
  /** Commands run one at a time, in the order typed, even when one is still measuring. */
  private queue: Promise<void> = Promise.resolve();

  constructor(private readonly env: ShellEnv, private readonly hooks: TerminalHooks, version: string) {
    this.root = h('div', { class: 'app-terminal app-flush' }, [this.out, h('div', { class: 'term-inputline' }, [this.prompt, this.input])]);
    this.input.addEventListener('keydown', (e) => this.onKey(e));
    // Click anywhere in the terminal to type — unless the visitor is selecting text.
    this.root.addEventListener('click', () => !window.getSelection()?.toString() && this.input.focus());
    this.print([line(`GinOS ${version} — gsh`, 'accent'), line('type "help" to look around. try:  ls   cat about.md   open papers   ncd', 'dim'), line('')]);
    this.refreshPrompt();
  }

  private promptText(): string {
    return `guest@ginos:${displayPath(this.state.cwd)}$`;
  }

  private refreshPrompt(): void {
    this.prompt.textContent = this.promptText();
  }

  private print(lines: readonly Line[]): void {
    this.out.append(...lines.map((l) => h('div', { class: `term-line ${l.tone}` }, [l.text])));
    this.root.scrollTop = this.root.scrollHeight;
  }

  private async apply(effect: Effect): Promise<void> {
    switch (effect.type) {
      case 'open':
        this.print([line(`opening ${effect.app}${effect.arg ? ` → ${effect.arg}` : ''}`, 'dim')]);
        this.hooks.open(effect.app, effect.arg);
        break;
      case 'clear':
        this.out.replaceChildren();
        break;
      case 'exit':
        this.hooks.exit();
        break;
      case 'reboot':
        this.hooks.reboot();
        break;
      case 'theme':
        this.print([line(this.hooks.theme(effect.value), 'dim')]);
        break;
      case 'flock':
        this.print([line(this.hooks.flock(effect.action, effect.value))]);
        break;
      case 'ncd':
        this.print(await ncdLines(effect.pairs));
        break;
      case 'gzip':
        this.print(await gzipLines(effect.label, effect.text));
        break;
    }
  }

  /** Run one line. Never rejects: whatever goes wrong is printed, so the queue keeps moving. */
  private async submit(text: string): Promise<void> {
    this.print([line(`${this.promptText()} ${text}`, 'dim')]);
    try {
      const result = runLine(text, this.state, this.env);
      this.state = result.state;
      this.recall = 0;
      this.print(result.lines);
      for (const effect of result.effects) await this.apply(effect);
    } catch (cause) {
      console.error('gsh:', cause);
      this.print([line(cause instanceof Error ? cause.message : 'something went wrong', 'error')]);
    }
    this.refreshPrompt();
  }

  private recallHistory(step: number): void {
    const { history } = this.state;
    this.recall = Math.min(Math.max(this.recall + step, 0), history.length);
    this.input.value = this.recall === 0 ? '' : history[history.length - this.recall];
  }

  private completeInput(): void {
    const done = complete(this.input.value, this.state, this.env);
    this.input.value = done.line;
    if (done.options.length > 0) this.print([line(done.options.join('  '), 'dim')]);
  }

  private onKey(e: KeyboardEvent): void {
    if (e.isComposing) return; // an input method is still composing this text
    if (e.key === 'Enter') {
      const text = this.input.value;
      this.input.value = '';
      this.queue = this.queue.then(() => this.submit(text));
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      this.recallHistory(e.key === 'ArrowUp' ? 1 : -1);
    } else if (e.key === 'Tab' && !e.shiftKey && this.input.value !== '') {
      // Tab completes only when there is something to complete; otherwise (and
      // with Shift) it moves focus as usual, so the keyboard is never trapped here.
      e.preventDefault();
      this.completeInput();
    } else if (e.key === 'l' && e.ctrlKey) {
      e.preventDefault();
      this.out.replaceChildren();
    }
  }
}

export function createTerminal(env: ShellEnv, hooks: TerminalHooks, version: string): HTMLElement {
  return new Terminal(env, hooks, version).root;
}
