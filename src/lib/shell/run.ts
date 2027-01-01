// The shell itself: parse a line, run the command, return what to print and do.
// Pure — it never touches the DOM; the terminal window applies the result.
import { FS_COMMANDS } from './commands-fs';
import { MISC_COMMANDS } from './commands-misc';
import { tokenize } from './tokenize';
import { accent, dim, error, plain, type Command, type CommandContext, type CommandOutput, type Result, type ShellEnv, type ShellState } from './types';
import { completePath, HOME } from './vfs';

function help(ctx: CommandContext): CommandOutput {
  const topic = findCommand(ctx.args[0] ?? '');
  if (topic) return { lines: [plain(`${topic.usage}  —  ${topic.summary}`)] };
  const visible = Object.entries(COMMANDS).filter(([, c]) => !c.hidden);
  const width = Math.max(...visible.map(([, c]) => c.usage.length));
  return {
    lines: [
      accent('commands'),
      ...visible.map(([, c]) => plain(`  ${c.usage.padEnd(width)}  ${c.summary}`)),
      plain(''),
      accent('apps (type the name to open)'),
      ...ctx.env.apps.map((a) => plain(`  ${a.id.padEnd(width)}  ${a.desc}`)),
      plain(''),
      dim('tab completes · ↑/↓ recall history'),
    ],
  };
}

export const COMMANDS: Readonly<Record<string, Command>> = {
  help: { summary: 'this list', usage: 'help [command]', run: help },
  ...FS_COMMANDS,
  ...MISC_COMMANDS,
};

/** Look a command up by name ("constructor", "toString" etc. are not commands). */
function findCommand(name: string): Command | undefined {
  return Object.hasOwn(COMMANDS, name) ? COMMANDS[name] : undefined;
}

export function initialState(): ShellState {
  return { cwd: HOME, history: [] };
}

export function runLine(line: string, state: ShellState, env: ShellEnv): Result {
  const trimmed = line.trim();
  if (!trimmed) return { lines: [], state, effects: [] };
  const [name, ...args] = tokenize(trimmed);
  const next: ShellState = { ...state, history: [...state.history, trimmed] };
  const command = findCommand(name);
  if (!command) {
    // An app name on its own opens that app.
    if (env.apps.some((a) => a.id === name)) return { lines: [], state: next, effects: [{ type: 'open', app: name }] };
    return { lines: [error(`gsh: command not found: ${name}`), dim('type "help" to see what works here')], state: next, effects: [] };
  }
  const out = command.run({ args, state: next, env });
  return { lines: out.lines ?? [], state: out.cwd ? { ...next, cwd: out.cwd } : next, effects: out.effects ?? [] };
}

function commonPrefix(options: readonly string[]): string {
  if (options.length === 0) return '';
  return options.reduce((prefix, option) => {
    let i = 0;
    while (i < prefix.length && prefix[i] === option[i]) i++;
    return prefix.slice(0, i);
  });
}

/** Tab completion: returns the (possibly extended) line and the candidates. */
export function complete(line: string, state: ShellState, env: ShellEnv): { line: string; options: string[] } {
  const lastSpace = line.lastIndexOf(' ');
  const head = line.slice(0, lastSpace + 1);
  const word = line.slice(lastSpace + 1);
  const firstWord = head.trim() === '';
  const names = [...Object.entries(COMMANDS).filter(([, c]) => !c.hidden).map(([n]) => n), ...env.apps.map((a) => a.id)];
  const options = firstWord
    ? names.filter((n) => n.startsWith(word)).sort()
    : [
        ...(head.trim() === 'open' ? env.apps.map((a) => a.id).filter((n) => n.startsWith(word)) : []),
        ...completePath(env.root, state.cwd, word),
      ];
  if (options.length === 0) return { line, options };
  const extended = options.length === 1 ? options[0] + (options[0].endsWith('/') ? '' : ' ') : commonPrefix(options);
  return { line: head + (extended.length >= word.length ? extended : word), options: options.length === 1 ? [] : options };
}
