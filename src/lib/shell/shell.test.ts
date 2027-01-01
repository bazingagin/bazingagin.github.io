import { describe, expect, it } from 'vitest';
import { measureNcd, ncd } from './ncd';
import { COMMANDS, complete, initialState, runLine } from './run';
import { buildSiteFs } from './site-fs';
import { tokenize } from './tokenize';
import type { ShellEnv, ShellState } from './types';
import { completePath, displayPath, HOME, lookup, normalize, walk } from './vfs';

const root = buildSiteFs({
  about: 'Hi, I am Gin.\nI like compression.',
  contact: 'email: gin at example dot org',
  papers: [
    { key: 'jiang-2023-low', bibtex: '@inproceedings{jiang-2023-low,\n  title = {Low-Resource Text Classification}\n}' },
    { key: 'jiang-2025-paris', bibtex: '@article{jiang-2025-paris,\n  title = {Paris}\n}' },
  ],
  projects: [{ id: 'paris', text: 'Paris — decentralized diffusion' }],
  posts: [{ slug: 'gzip', text: 'gzip+kNN\n2023-12-31' }],
});

const env: ShellEnv = {
  root,
  apps: [
    { id: 'about', desc: 'who I am' },
    { id: 'papers', desc: 'publications' },
  ],
  facts: [
    ['os', 'GinOS 3.0'],
    ['papers', '2'],
  ],
  now: () => new Date('2026-12-30T12:00:00Z'),
};

const run = (line: string, state: ShellState = initialState()) => runLine(line, state, env);
const text = (line: string, state?: ShellState) => run(line, state).lines.map((l) => l.text);

describe('tokenize', () => {
  it('splits on spaces and honours quotes', () => {
    expect(tokenize('ncd "a b"  \'c d\' e')).toEqual(['ncd', 'a b', 'c d', 'e']);
    expect(tokenize('   ')).toEqual([]);
    expect(tokenize('echo ""')).toEqual(['echo', '']);
    expect(tokenize('say "it\'s"')).toEqual(['say', "it's"]);
  });
});

describe('vfs', () => {
  it('normalises relative, parent and home paths', () => {
    expect(normalize('/home/gin', 'papers')).toBe('/home/gin/papers');
    expect(normalize('/home/gin/papers', '../blog/./gzip.md')).toBe('/home/gin/blog/gzip.md');
    expect(normalize('/home/gin', '~')).toBe(HOME);
    expect(normalize('/', '~/blog')).toBe('/home/gin/blog');
    expect(normalize('/home', '../../..')).toBe('/');
  });

  it('looks up files and folders', () => {
    expect(lookup(root, '/home/gin/about.md')?.kind).toBe('file');
    expect(lookup(root, '/home/gin/papers')?.kind).toBe('dir');
    expect(lookup(root, '/home/gin/nope')).toBeNull();
    expect(lookup(root, '/home/gin/about.md/x')).toBeNull();
    expect(lookup(root, '/')).toBe(root);
  });

  it('shows home-relative paths with "~"', () => {
    expect(displayPath('/home/gin')).toBe('~');
    expect(displayPath('/home/gin/blog')).toBe('~/blog');
    expect(displayPath('/home')).toBe('/home');
  });

  it('walks every file and completes path prefixes', () => {
    expect(walk(root, '/').map((f) => f.path)).toContain('/home/gin/papers/jiang-2025-paris.bib');
    expect(completePath(root, HOME, 'p')).toEqual(['papers/', 'projects/']);
    expect(completePath(root, HOME, 'papers/jiang-2025')).toEqual(['papers/jiang-2025-paris.bib']);
    expect(completePath(root, HOME, 'about.md/')).toEqual([]);
  });
});

describe('filesystem commands', () => {
  it('ls lists the home folder, a sub-folder or a single file', () => {
    expect(text('ls')).toEqual(['about.md', 'contact.txt', 'papers/', 'projects/', 'blog/']);
    expect(text('ls papers')).toEqual(['jiang-2023-low.bib', 'jiang-2025-paris.bib']);
    expect(text('ls about.md')).toEqual(['about.md']);
    expect(text('ls nope')[0]).toMatch(/No such file/);
  });

  it('cd changes directory and pwd reports it; state is not mutated', () => {
    const start = initialState();
    const moved = run('cd papers', start);
    expect(moved.state.cwd).toBe('/home/gin/papers');
    expect(start.cwd).toBe(HOME);
    expect(start.history).toEqual([]);
    expect(text('pwd', moved.state)).toEqual(['/home/gin/papers']);
    expect(run('cd', moved.state).state.cwd).toBe(HOME);
    expect(text('cd about.md')[0]).toMatch(/Not a directory/);
    expect(text('cd nope')[0]).toMatch(/No such file/);
  });

  it('cat prints files and explains failures', () => {
    expect(text('cat about.md')).toEqual(['Hi, I am Gin.', 'I like compression.']);
    expect(text('cat papers')[0]).toMatch(/Is a directory/);
    expect(text('cat nope')[0]).toMatch(/No such file/);
    expect(text('cat')[0]).toMatch(/usage/);
  });

  it('tree draws the hierarchy', () => {
    const out = text('tree');
    expect(out[0]).toBe('~');
    expect(out).toContain('├── papers/');
    expect(out).toContain('│   └── jiang-2025-paris.bib');
    expect(out[out.length - 1]).toBe('    └── gzip.md');
    expect(text('tree nope')[0]).toMatch(/No such file/);
  });

  it('grep searches file contents, case-insensitively', () => {
    expect(text('grep COMPRESSION')).toEqual(['~/about.md: I like compression.']);
    expect(text('grep paris papers')).toEqual(['~/papers/jiang-2025-paris.bib: @article{jiang-2025-paris,', '~/papers/jiang-2025-paris.bib: title = {Paris}']);
    expect(text('grep zzz')[0]).toMatch(/no matches/);
    expect(text('grep')[0]).toMatch(/usage/);
    expect(text('grep x nope')[0]).toMatch(/No such file/);
  });

  it('grep caps long result lists', () => {
    const big = buildSiteFs({ about: Array(30).fill('needle').join('\n'), contact: '', papers: [], projects: [], posts: [] });
    const out = runLine('grep needle', initialState(), { ...env, root: big }).lines;
    expect(out).toHaveLength(17);
    expect(out[16].text).toBe('… and 14 more');
  });

  it('open launches apps, files and folders', () => {
    expect(run('open papers').effects).toEqual([{ type: 'open', app: 'papers' }]);
    expect(run('open papers/jiang-2025-paris.bib').effects).toEqual([{ type: 'open', app: 'papers', arg: 'jiang-2025-paris' }]);
    expect(run('open blog').effects).toEqual([{ type: 'open', app: 'blog' }]);
    expect(run('open blog/gzip.md').effects).toEqual([{ type: 'open', app: 'post', arg: 'gzip' }]);
    expect(text('open nope')[0]).toMatch(/No such file/);
    expect(text('open /home')[0]).toMatch(/nothing knows how to open/);
    expect(text('open')[0]).toMatch(/usage/);
  });
});

describe('other commands', () => {
  it('an app name on its own opens the app', () => {
    expect(run('about').effects).toEqual([{ type: 'open', app: 'about' }]);
  });

  it('unknown commands get a hint, and blank lines do nothing', () => {
    expect(text('frobnicate')).toEqual(['gsh: command not found: frobnicate', 'type "help" to see what works here']);
    const start = initialState();
    expect(run('   ', start)).toEqual({ lines: [], state: start, effects: [] });
  });

  it('words that exist on every JS object are not commands', () => {
    for (const word of ['constructor', 'toString', '__proto__', 'hasOwnProperty']) {
      expect(text(word)[0], word).toBe(`gsh: command not found: ${word}`);
    }
    expect(text('help constructor').join('\n')).toContain('commands');
  });

  it('help lists commands and apps but not easter eggs', () => {
    const out = text('help').join('\n');
    expect(out).toContain('ncd "<a>" "<b>"');
    expect(out).toContain('publications');
    expect(out).not.toContain('sudo');
    expect(text('help ls')).toEqual(['ls [path]  —  list files']);
  });

  it('records history', () => {
    const one = run('pwd');
    const two = run('history', one.state);
    expect(two.lines.map((l) => l.text)).toEqual(['  1  pwd', '  2  history']);
  });

  it('simple info commands', () => {
    expect(text('whoami')).toEqual(['guest']);
    expect(text('echo hello  "big world"')).toEqual(['hello big world']);
    expect(text('date')[0]).toContain('2026');
    const fetch = text('neofetch');
    expect(fetch).toContain('  os      GinOS 3.0');
    expect(fetch).toContain('  papers  2');
  });

  it('effect commands', () => {
    expect(run('clear').effects).toEqual([{ type: 'clear' }]);
    expect(run('exit').effects).toEqual([{ type: 'exit' }]);
    expect(run('reboot').effects).toEqual([{ type: 'reboot' }]);
    expect(run('theme').effects).toEqual([{ type: 'theme', value: 'toggle' }]);
    expect(run('theme dark').effects).toEqual([{ type: 'theme', value: 'dark' }]);
    expect(text('theme purple')[0]).toMatch(/usage/);
  });

  it('flock validates its argument', () => {
    expect(run('flock').effects).toEqual([{ type: 'flock', action: 'status' }]);
    expect(run('flock scatter').effects).toEqual([{ type: 'flock', action: 'scatter' }]);
    expect(run('flock 500').effects).toEqual([{ type: 'flock', action: 'count', value: 500 }]);
    expect(text('flock 99999')[0]).toMatch(/usage/);
    expect(text('flock many')[0]).toMatch(/usage/);
  });

  it('ncd runs the blog example by default, or compares two texts', () => {
    const example = run('ncd');
    const [effect] = example.effects;
    expect(effect.type === 'ncd' && effect.pairs.length).toBe(2);
    expect(run('ncd "a b" c').effects).toEqual([{ type: 'ncd', pairs: [['a b', 'c']] }]);
    expect(text('ncd onlyone')[0]).toMatch(/usage/);
  });

  it('gzip measures a file or literal text', () => {
    expect(run('gzip about.md').effects).toEqual([{ type: 'gzip', label: 'about.md', text: 'Hi, I am Gin.\nI like compression.' }]);
    expect(run('gzip hello hello').effects).toEqual([{ type: 'gzip', label: 'text', text: 'hello hello' }]);
    expect(text('gzip papers')[0]).toMatch(/Is a directory/);
    expect(text('gzip')[0]).toMatch(/usage/);
  });

  it('easter eggs answer in character', () => {
    expect(text('sudo rm -rf /')[0]).toMatch(/sudoers/);
    expect(text('rm about.md')[0]).toMatch(/read-only/);
    expect(text('vim')[0]).toMatch(/vim/);
  });

  it('every command has usage text', () => {
    for (const [name, c] of Object.entries(COMMANDS)) expect(c.usage, name).toBeTruthy();
  });
});

describe('complete', () => {
  const state = initialState();
  it('completes command and app names', () => {
    expect(complete('neo', state, env)).toEqual({ line: 'neofetch ', options: [] });
    expect(complete('p', state, env)).toEqual({ line: 'p', options: ['papers', 'pwd'] });
    expect(complete('zz', state, env)).toEqual({ line: 'zz', options: [] });
  });

  it('completes paths, extending to the common prefix', () => {
    expect(complete('cat ab', state, env)).toEqual({ line: 'cat about.md ', options: [] });
    expect(complete('cd pa', state, env)).toEqual({ line: 'cd papers/', options: [] });
    expect(complete('cat papers/j', state, env)).toEqual({
      line: 'cat papers/jiang-202',
      options: ['papers/jiang-2023-low.bib', 'papers/jiang-2025-paris.bib'],
    });
  });

  it('offers apps as well as files after "open"', () => {
    expect(complete('open ab', state, env).options).toEqual(['about', 'about.md']);
  });
});

describe('ncd', () => {
  it('computes the normalized compression distance', () => {
    expect(ncd(72, 72, 122)).toBeCloseTo((122 - 72) / 72);
    expect(ncd(10, 20, 25)).toBeCloseTo(0.75);
    expect(() => ncd(0, 0, 0)).toThrow(RangeError);
  });

  it('measures two texts joined by a space', async () => {
    const seen: string[] = [];
    const report = await measureNcd('aa', 'bbbb', async (t) => {
      seen.push(t);
      return t.length;
    });
    expect(seen).toEqual(['aa', 'bbbb', 'aa bbbb']);
    expect(report).toEqual({ cx: 2, cy: 4, cxy: 7, distance: 1.25 });
  });
});
