import type { VDir } from './vfs';

export type Tone = 'plain' | 'dim' | 'error' | 'accent';

export interface Line {
  readonly text: string;
  readonly tone: Tone;
}

/** Things a command asks the OS to do; the terminal UI carries them out. */
export type Effect =
  | { readonly type: 'open'; readonly app: string; readonly arg?: string }
  | { readonly type: 'clear' }
  | { readonly type: 'exit' }
  | { readonly type: 'reboot' }
  | { readonly type: 'theme'; readonly value: 'light' | 'dark' | 'toggle' }
  | { readonly type: 'flock'; readonly action: 'on' | 'off' | 'scatter' | 'status' | 'count'; readonly value?: number }
  | { readonly type: 'ncd'; readonly pairs: ReadonlyArray<readonly [string, string]> }
  | { readonly type: 'gzip'; readonly label: string; readonly text: string };

export interface AppInfo {
  readonly id: string;
  readonly desc: string;
}

export interface ShellEnv {
  readonly root: VDir;
  readonly apps: readonly AppInfo[];
  /** Rows shown by `neofetch`, e.g. ["papers", "15"]. */
  readonly facts: ReadonlyArray<readonly [string, string]>;
  readonly now: () => Date;
}

export interface ShellState {
  readonly cwd: string;
  readonly history: readonly string[];
}

export interface Result {
  readonly lines: readonly Line[];
  readonly state: ShellState;
  readonly effects: readonly Effect[];
}

export interface CommandContext {
  readonly args: readonly string[];
  readonly state: ShellState;
  readonly env: ShellEnv;
}

export interface CommandOutput {
  readonly lines?: readonly Line[];
  readonly effects?: readonly Effect[];
  readonly cwd?: string;
}

export interface Command {
  readonly summary: string;
  readonly usage: string;
  /** Hidden commands work but are left out of `help` (easter eggs). */
  readonly hidden?: boolean;
  readonly run: (ctx: CommandContext) => CommandOutput;
}

export const plain = (text: string): Line => ({ text, tone: 'plain' });
export const dim = (text: string): Line => ({ text, tone: 'dim' });
export const accent = (text: string): Line => ({ text, tone: 'accent' });
export const error = (text: string): Line => ({ text, tone: 'error' });
