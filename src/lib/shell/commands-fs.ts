// Filesystem commands: ls, cd, pwd, cat, tree, grep, open.
import { accent, dim, error, plain, type Command, type CommandContext, type CommandOutput, type Line } from './types';
import { displayPath, HOME, lookup, normalize, walk, type VNode } from './vfs';

const GREP_LIMIT = 16;
const GREP_WIDTH = 96;

function resolve(ctx: CommandContext, path: string): { abs: string; node: VNode | null } {
  const abs = normalize(ctx.state.cwd, path);
  return { abs, node: lookup(ctx.env.root, abs) };
}

const missing = (cmd: string, path: string) => error(`${cmd}: ${path}: No such file or directory`);

function ls(ctx: CommandContext): CommandOutput {
  const path = ctx.args[0] ?? '.';
  const { node } = resolve(ctx, path);
  if (!node) return { lines: [missing('ls', path)] };
  if (node.kind === 'file') return { lines: [plain(node.name)] };
  return { lines: node.children.map((c) => (c.kind === 'dir' ? accent(`${c.name}/`) : plain(c.name))) };
}

function cd(ctx: CommandContext): CommandOutput {
  const path = ctx.args[0] ?? HOME;
  const { abs, node } = resolve(ctx, path);
  if (!node) return { lines: [missing('cd', path)] };
  if (node.kind !== 'dir') return { lines: [error(`cd: ${path}: Not a directory`)] };
  return { cwd: abs };
}

function cat(ctx: CommandContext): CommandOutput {
  if (ctx.args.length === 0) return { lines: [dim('usage: cat <file>')] };
  const lines = ctx.args.flatMap((path): Line[] => {
    const { node } = resolve(ctx, path);
    if (!node) return [missing('cat', path)];
    if (node.kind === 'dir') return [error(`cat: ${path}: Is a directory`)];
    return node.content.split('\n').map(plain);
  });
  return { lines };
}

function treeLines(node: VNode, prefix: string): Line[] {
  if (node.kind === 'file') return [];
  return node.children.flatMap((child, i) => {
    const last = i === node.children.length - 1;
    const label = child.kind === 'dir' ? accent(`${prefix}${last ? '└── ' : '├── '}${child.name}/`) : plain(`${prefix}${last ? '└── ' : '├── '}${child.name}`);
    return [label, ...treeLines(child, `${prefix}${last ? '    ' : '│   '}`)];
  });
}

function tree(ctx: CommandContext): CommandOutput {
  const path = ctx.args[0] ?? '.';
  const { abs, node } = resolve(ctx, path);
  if (!node) return { lines: [missing('tree', path)] };
  return { lines: [accent(displayPath(abs)), ...treeLines(node, '')] };
}

function grep(ctx: CommandContext): CommandOutput {
  const [term, path = '.'] = ctx.args;
  if (!term) return { lines: [dim('usage: grep <word> [path]')] };
  const { abs, node } = resolve(ctx, path);
  if (!node) return { lines: [missing('grep', path)] };
  const needle = term.toLowerCase();
  const hits = walk(node, abs).flatMap(({ path: filePath, file }) =>
    file.content
      .split('\n')
      .filter((line) => line.toLowerCase().includes(needle))
      .map((line) => `${displayPath(filePath)}: ${line.trim().slice(0, GREP_WIDTH)}`),
  );
  if (hits.length === 0) return { lines: [dim(`no matches for "${term}"`)] };
  const extra = hits.length - GREP_LIMIT;
  return { lines: [...hits.slice(0, GREP_LIMIT).map(plain), ...(extra > 0 ? [dim(`… and ${extra} more`)] : [])] };
}

function open(ctx: CommandContext): CommandOutput {
  const target = ctx.args[0];
  if (!target) return { lines: [dim(`usage: open <app|file>   apps: ${ctx.env.apps.map((a) => a.id).join(' ')}`)] };
  if (ctx.env.apps.some((a) => a.id === target)) return { effects: [{ type: 'open', app: target }] };
  const { node } = resolve(ctx, target);
  if (!node) return { lines: [missing('open', target)] };
  if (!node.open) return { lines: [error(`open: ${target}: nothing knows how to open this`)] };
  return { effects: [{ type: 'open', ...node.open }] };
}

export const FS_COMMANDS: Readonly<Record<string, Command>> = {
  ls: { summary: 'list files', usage: 'ls [path]', run: ls },
  cd: { summary: 'change directory', usage: 'cd [path]', run: cd },
  pwd: { summary: 'print working directory', usage: 'pwd', run: (ctx) => ({ lines: [plain(ctx.state.cwd)] }) },
  cat: { summary: 'print a file', usage: 'cat <file>', run: cat },
  tree: { summary: 'show the folder tree', usage: 'tree [path]', run: tree },
  grep: { summary: 'search inside files', usage: 'grep <word> [path]', run: grep },
  open: { summary: 'open an app or a file in a window', usage: 'open <app|file>', run: open },
};
