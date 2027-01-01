// A tiny read-only virtual filesystem: the site's content as files and folders.

/** What `open <file>` should do: bring up an app, optionally at an item. */
export interface OpenTarget {
  readonly app: string;
  readonly arg?: string;
}

export interface VFile {
  readonly kind: 'file';
  readonly name: string;
  readonly content: string;
  readonly open?: OpenTarget;
}

export interface VDir {
  readonly kind: 'dir';
  readonly name: string;
  readonly children: readonly VNode[];
  readonly open?: OpenTarget;
}

export type VNode = VFile | VDir;

export const HOME = '/home/gin';

export function file(name: string, content: string, open?: OpenTarget): VFile {
  return { kind: 'file', name, content, open };
}

export function dir(name: string, children: readonly VNode[], open?: OpenTarget): VDir {
  return { kind: 'dir', name, children, open };
}

/** Resolve `path` against `cwd` into a clean absolute path ("~", ".", ".." handled). */
export function normalize(cwd: string, path: string): string {
  const expanded = path === '~' || path.startsWith('~/') ? HOME + path.slice(1) : path;
  const absolute = expanded.startsWith('/') ? expanded : `${cwd}/${expanded}`;
  const parts: string[] = [];
  for (const part of absolute.split('/')) {
    if (part === '' || part === '.') continue;
    if (part === '..') parts.pop();
    else parts.push(part);
  }
  return `/${parts.join('/')}`;
}

export function lookup(root: VDir, absolutePath: string): VNode | null {
  let node: VNode = root;
  for (const part of absolutePath.split('/').filter(Boolean)) {
    if (node.kind !== 'dir') return null;
    const child: VNode | undefined = node.children.find((c) => c.name === part);
    if (!child) return null;
    node = child;
  }
  return node;
}

/** "~/papers" style display of an absolute path. */
export function displayPath(absolutePath: string): string {
  return absolutePath === HOME || absolutePath.startsWith(`${HOME}/`) ? `~${absolutePath.slice(HOME.length)}` : absolutePath;
}

/** Every file under `node`, with its absolute path. */
export function walk(node: VNode, path: string): Array<{ path: string; file: VFile }> {
  if (node.kind === 'file') return [{ path, file: node }];
  return node.children.flatMap((child) => walk(child, `${path === '/' ? '' : path}/${child.name}`));
}

/** Names in the directory of `partial` that start with its last segment. */
export function completePath(root: VDir, cwd: string, partial: string): string[] {
  const slash = partial.lastIndexOf('/');
  const base = slash >= 0 ? partial.slice(0, slash + 1) : '';
  const prefix = partial.slice(slash + 1);
  const parent = lookup(root, normalize(cwd, base || '.'));
  if (!parent || parent.kind !== 'dir') return [];
  return parent.children
    .filter((c) => c.name.startsWith(prefix))
    .map((c) => `${base}${c.name}${c.kind === 'dir' ? '/' : ''}`);
}
