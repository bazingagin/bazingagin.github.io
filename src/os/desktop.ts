// The desktop: knows the apps, opens their windows, and owns the terminal.
import { formatHash, type Route } from '../lib/route';
import { buildSiteFs } from '../lib/shell/site-fs';
import { nextLayout, parseLayout } from '../lib/wm/mode';
import type { ShellEnv } from '../lib/shell/types';
import { initFlockPanel } from './apps/flock-panel';
import { initPapers, showPapers, showProject } from './apps/papers';
import { postContent } from './apps/posts';
import { reboot } from './boot';
import { renderDock } from './dock';
import { store } from './dom';
import type { LauncherItem } from './launcher';
import type { Sky } from './sky';
import { createTerminal, type TerminalHooks } from './terminal';
import { setTheme } from './theme';
import type { OsData } from './types';
import { WindowManager, type LayoutMode } from './wm';

interface Parts {
  readonly data: OsData;
  readonly layer: HTMLElement;
  readonly dock: HTMLElement;
  readonly sky: Sky | null;
  /** Menu-bar button that shows and switches the window layout. */
  readonly layoutButton: HTMLElement | null;
}

const POST_WINDOW = { width: 880, height: 700, grow: true };
const LAYOUT_KEY = 'ginos-windows';
/** How each layout is shown in the menu bar (the symbols tiling window managers use). */
const LAYOUT_SIGN: Record<LayoutMode, string> = { single: '[M]', tile: '[]=', float: '><>' };
const LAYOUT_HINT: Record<LayoutMode, string> = {
  single: 'One window at a time. Click to tile them side by side.',
  tile: 'Windows tile side by side. Click to let them float.',
  float: 'Windows float freely. Click to show one at a time.',
};
/** Space kept between the desktop icons and the windows (px). */
const ICON_GAP = 14;

function routeOf(windowId: string | null): Route | null {
  if (!windowId) return null;
  const [app, arg] = windowId.split(':');
  return arg ? { app, arg } : { app };
}

function flockReport(sky: Sky | null, action: string, value?: number): string {
  if (!sky) return 'no starlings in this browser.';
  if (action === 'on' || action === 'off') {
    sky.setOn(action === 'on');
    return action === 'on' ? 'the starlings are back.' : 'the starlings have gone to roost.';
  }
  if (action === 'scatter') {
    sky.runner.burst();
    return 'scattered. they will regroup — nobody told them to.';
  }
  if (action === 'count' && value !== undefined) sky.runner.setCount(value);
  const stats = sky.runner.stats();
  return `${stats.count} starlings, ${!sky.isOn() ? 'roosting' : stats.running ? 'flying' : 'paused'}, order ${stats.polarization.toFixed(2)} (0 = chaos, 1 = aligned)`;
}

export class Desktop {
  readonly wm: WindowManager;
  private readonly data: OsData;
  private readonly sky: Sky | null;
  /** Each app's <section> (its content's home while no window shows it). */
  private readonly sections = new Map<string, HTMLElement>();
  /** Each app's content element, captured once so it is found wherever it currently sits. */
  private readonly contents = new Map<string, HTMLElement>();
  private terminal: HTMLElement | null = null;
  private readonly layoutButton: HTMLElement | null;

  constructor({ data, layer, dock, sky, layoutButton }: Parts) {
    this.data = data;
    this.sky = sky;
    this.layoutButton = layoutButton;
    const icons = document.querySelector<HTMLElement>('.icon-field');
    this.wm = new WindowManager(
      layer,
      {
        onChange: () => {
          renderDock(dock, this.wm);
          // Browsers limit how often the address may be rewritten, so only do it when it changes.
          const hash = formatHash(routeOf(this.wm.activeId));
          if (hash !== location.hash) history.replaceState(null, '', hash || location.pathname);
        },
        anchorOf: (id) => {
          const chip = dock.querySelector(`[data-win-id="${CSS.escape(id)}"]`)?.getBoundingClientRect();
          // No chip to aim at (the dock is hidden on phones): the window pops in place instead.
          return chip && chip.width > 0 ? chip : null;
        },
        reservedLeft: () => (icons ? icons.getBoundingClientRect().right - layer.getBoundingClientRect().left + ICON_GAP : 0),
        // No window left to take the keyboard: go to the window's dock chip, else its desktop icon.
        focusAway: (id) => {
          const app = id.startsWith('post:') ? 'blog' : id;
          const chip = dock.querySelector<HTMLElement>(`[data-win-id="${CSS.escape(id)}"]`);
          (chip ?? icons?.querySelector<HTMLElement>(`[data-app="${CSS.escape(app)}"]`))?.focus({ preventScroll: true });
        },
      },
      parseLayout(store.get(LAYOUT_KEY)),
    );
    this.showLayout();
    document.querySelectorAll<HTMLElement>('[data-app-src]').forEach((section) => {
      const id = section.dataset.appSrc ?? '';
      this.sections.set(id, section);
      if (section.firstElementChild instanceof HTMLElement) this.contents.set(id, section.firstElementChild);
    });
    const papers = this.contents.get('papers');
    if (papers) initPapers(papers);
    const flock = this.contents.get('flock');
    if (flock) initFlockPanel(flock, sky);
  }

  /** Open an app's window; `from` is what was clicked, so the window can grow out of it. */
  open(app: string, arg?: string, from?: Element | null): void {
    const origin = from ?? null;
    if (app === 'post') {
      this.openPost(arg, origin);
      return;
    }
    const def = this.data.apps.find((a) => a.id === app);
    if (!def) return;
    const frame = { id: app, app, title: def.title, width: def.width, height: def.height, grow: def.reader };
    if (app === 'terminal') {
      this.openTerminal(frame, origin);
      return;
    }
    const content = this.contents.get(app);
    if (!content) return;
    this.wm.open({ ...frame, content, home: this.sections.get(app) }, origin);
    if (app === 'papers') showPapers(content, arg);
    if (app === 'projects') showProject(content, arg);
  }

  launcherItems(): LauncherItem[] {
    const cards = (kind: string, app: string, labelSelector: string): LauncherItem[] =>
      [...(this.contents.get(app)?.querySelectorAll<HTMLElement>('[data-key]') ?? [])].map((node) => ({
        kind,
        label: node.querySelector(labelSelector)?.textContent?.trim() ?? '',
        keywords: node.dataset.text ?? node.textContent?.slice(0, 200) ?? '',
        run: () => this.open(app, node.dataset.key),
      }));
    return [
      ...this.data.apps.map((a) => ({ kind: 'app', label: a.label, keywords: a.desc, run: () => this.open(a.id) })),
      ...this.data.posts.map((p) => ({ kind: 'post', label: p.title, run: () => this.open('post', p.slug) })),
      ...cards('project', 'projects', '.project-name'),
      ...cards('paper', 'papers', '.paper-title'),
      { kind: 'action', label: 'Switch light / dark theme', run: () => void setTheme('toggle') },
      { kind: 'action', label: 'Change the window layout', keywords: 'layout single one tile tiling float floating arrange', run: () => this.toggleLayout() },
      { kind: 'action', label: 'Scatter the starlings', run: () => this.sky?.runner.burst() },
    ];
  }

  /** Step to the next window layout (one at a time, tiled, floating) and remember the choice. */
  toggleLayout(): void {
    const next = nextLayout(this.wm.layout);
    this.wm.setLayout(next);
    store.set(LAYOUT_KEY, next);
    this.showLayout();
  }

  private showLayout(): void {
    if (!this.layoutButton) return;
    this.layoutButton.textContent = LAYOUT_SIGN[this.wm.layout];
    this.layoutButton.title = LAYOUT_HINT[this.wm.layout];
    this.layoutButton.setAttribute('aria-label', `Window layout. ${LAYOUT_HINT[this.wm.layout]}`);
  }

  private openPost(slug: string | undefined, origin: Element | null): void {
    const post = this.data.posts.find((p) => p.slug === slug);
    if (!post) return;
    this.wm.open({ id: `post:${post.slug}`, app: 'post', title: `${post.title} — ~/blog/${post.slug}.md`, content: postContent(post.slug, post.url), ...POST_WINDOW }, origin);
  }

  private openTerminal(frame: { id: string; app: string; title: string; width: number; height: number; grow: boolean }, origin: Element | null): void {
    const terminal = (this.terminal ??= createTerminal(this.shellEnv(), this.terminalHooks(), this.data.version));
    // Whenever the terminal's window is handed the keyboard, the prompt takes it.
    this.wm.open({ ...frame, content: terminal, focus: () => terminal.querySelector<HTMLInputElement>('.term-input') }, origin);
  }

  private shellEnv(): ShellEnv {
    const { data } = this;
    return { root: buildSiteFs(data.fs), apps: data.apps.map(({ id, desc }) => ({ id, desc })), facts: data.facts, now: () => new Date() };
  }

  private terminalHooks(): TerminalHooks {
    return {
      // Opened from the prompt, so closing the new window leads back to the terminal.
      open: (app, arg) => this.open(app, arg, this.terminal?.querySelector('.term-inputline')),
      theme: (value) => `theme: ${setTheme(value)}`,
      flock: (action, value) => flockReport(this.sky, action, value),
      reboot,
      exit: () => this.wm.close('terminal'),
    };
  }
}
