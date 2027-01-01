// Everything that is not about files: info, toys and easter eggs.
import { NCD_EXAMPLE } from './ncd';
import { accent, dim, error, plain, type Command, type CommandContext, type CommandOutput, type Line } from './types';
import { lookup, normalize } from './vfs';

const LOGO = ['   ______ _       ____  _____', '  / ____/(_)___  / __ \\/ ___/', ' / / __/ / __ \\/ / / /\\__ \\ ', '/ /_/ / / / / / /_/ /___/ / ', '\\____/_/_/ /_/\\____//____/  '];

function neofetch(ctx: CommandContext): CommandOutput {
  const width = Math.max(...ctx.env.facts.map(([k]) => k.length));
  const facts: Line[] = ctx.env.facts.map(([k, v]) => plain(`  ${k.padEnd(width)}  ${v}`));
  return { lines: [...LOGO.map(accent), plain(''), ...facts] };
}

function history(ctx: CommandContext): CommandOutput {
  return { lines: ctx.state.history.map((cmd, i) => plain(`${String(i + 1).padStart(3)}  ${cmd}`)) };
}

function theme(ctx: CommandContext): CommandOutput {
  const value = ctx.args[0] ?? 'toggle';
  if (value !== 'light' && value !== 'dark' && value !== 'toggle') return { lines: [dim('usage: theme [light|dark]')] };
  return { effects: [{ type: 'theme', value }] };
}

function flock(ctx: CommandContext): CommandOutput {
  const arg = ctx.args[0] ?? 'status';
  if (arg === 'on' || arg === 'off' || arg === 'scatter' || arg === 'status') return { effects: [{ type: 'flock', action: arg }] };
  const count = Number(arg);
  if (Number.isInteger(count) && count >= 1 && count <= 3000) return { effects: [{ type: 'flock', action: 'count', value: count }] };
  return { lines: [dim('usage: flock [on|off|scatter|status|<number of birds, 1-3000>]')] };
}

function ncdCommand(ctx: CommandContext): CommandOutput {
  const [a, b] = ctx.args;
  if (a === undefined) {
    const { x1, x2, x3 } = NCD_EXAMPLE;
    return {
      lines: [dim('no arguments — running the example from the gzip+kNN post:'), plain(`x1 = "${x1}"`), plain(`x2 = "${x2}"`), plain(`x3 = "${x3}"`)],
      effects: [{ type: 'ncd', pairs: [[x1, x2], [x1, x3]] }],
    };
  }
  if (b === undefined) return { lines: [dim('usage: ncd "<text a>" "<text b>"   (smaller distance = more alike)')] };
  return { effects: [{ type: 'ncd', pairs: [[a, b]] }] };
}

function gzip(ctx: CommandContext): CommandOutput {
  if (ctx.args.length === 0) return { lines: [dim('usage: gzip <file|text>   (shows the compressed size; nothing is written)')] };
  const node = ctx.args.length === 1 ? lookup(ctx.env.root, normalize(ctx.state.cwd, ctx.args[0])) : null;
  if (node?.kind === 'dir') return { lines: [error(`gzip: ${ctx.args[0]}: Is a directory`)] };
  const text = node ? node.content : ctx.args.join(' ');
  return { effects: [{ type: 'gzip', label: node ? node.name : 'text', text }] };
}

const say = (...lines: Line[]) => (): CommandOutput => ({ lines });

export const MISC_COMMANDS: Readonly<Record<string, Command>> = {
  whoami: { summary: 'who is at the keyboard', usage: 'whoami', run: say(plain('guest')) },
  neofetch: { summary: 'system summary', usage: 'neofetch', run: neofetch },
  date: { summary: 'current date and time', usage: 'date', run: (ctx) => ({ lines: [plain(ctx.env.now().toString())] }) },
  echo: { summary: 'print text', usage: 'echo <text>', run: (ctx) => ({ lines: [plain(ctx.args.join(' '))] }) },
  history: { summary: 'commands typed so far', usage: 'history', run: history },
  ncd: { summary: 'gzip distance between two texts', usage: 'ncd "<a>" "<b>"', run: ncdCommand },
  gzip: { summary: 'compressed size of a file or text', usage: 'gzip <file|text>', run: gzip },
  flock: { summary: 'control the starlings', usage: 'flock [on|off|scatter|status|<n>]', run: flock },
  theme: { summary: 'switch light / dark', usage: 'theme [light|dark]', run: theme },
  clear: { summary: 'clear the screen', usage: 'clear', run: () => ({ effects: [{ type: 'clear' }] }) },
  reboot: { summary: 'restart GinOS', usage: 'reboot', run: () => ({ effects: [{ type: 'reboot' }] }) },
  exit: { summary: 'close the terminal', usage: 'exit', run: () => ({ effects: [{ type: 'exit' }] }) },
  sudo: { summary: '', usage: 'sudo', hidden: true, run: say(error('guest is not in the sudoers file. This incident will be reported.')) },
  rm: { summary: '', usage: 'rm', hidden: true, run: say(error('rm: read-only file system (nice try)')) },
  vim: { summary: '', usage: 'vim', hidden: true, run: say(dim('you are now stuck in vim. just kidding — this filesystem is read-only.')) },
};
