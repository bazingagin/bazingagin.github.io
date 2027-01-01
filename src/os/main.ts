// GinOS start-up: read the page's data, build the desktop, wire the input.
import { parseHash, postSlugFromUrl } from '../lib/route';
import { reboot, runBoot } from './boot';
import { startClock } from './clock';
import { Desktop } from './desktop';
import { isSmallScreen, readJson, scrollWithin } from './dom';
import { wireEmail } from './email';
import { createLauncher, type Launcher } from './launcher';
import { startSky, type Sky } from './sky';
import { setTheme } from './theme';
import type { OsData } from './types';

const SITE_ORIGIN = 'https://bazingagin.github.io';
const BIRD_LABEL_MS = 1000;

function bootLines(data: OsData, sky: Sky | null): string[] {
  const fact = (name: string) => data.facts.find(([key]) => key === name)?.[1] ?? '?';
  const birds = sky ? `${sky.runner.count} (no leader elected)` : 'none (canvas unavailable)';
  return [
    `GinOS ${data.version}`,
    '',
    '[ ok ] mounting /home/gin',
    `[ ok ] gunzip papers.bib.gz ......... ${fact('papers')} entries`,
    `[ ok ] loading blog ................. ${fact('posts')} posts`,
    `[ ok ] releasing starlings .......... ${birds}`,
    '[ ok ] window manager ready',
    '',
  ];
}

/** Links inside windows: in-page anchors scroll the window; post links open windows. */
function handleLink(link: HTMLAnchorElement, desktop: Desktop): boolean {
  const href = link.getAttribute('href') ?? '';
  const win = link.closest<HTMLElement>('.win');
  if (href.startsWith('#') && win) {
    const target = win.querySelector<HTMLElement>(`#${CSS.escape(decodeURIComponent(href.slice(1)))}`);
    if (target) scrollWithin(target);
    return true;
  }
  const slug = postSlugFromUrl(link.href, [location.origin, SITE_ORIGIN]);
  if (!slug) return false;
  desktop.open('post', slug, link);
  return true;
}

function wireClicks(desktop: Desktop, launcher: Launcher): void {
  document.addEventListener('click', (e) => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey) return;
    const target = e.target as HTMLElement;
    const opener = target.closest<HTMLElement>('[data-open]');
    const action = target.closest<HTMLElement>('[data-action]')?.dataset.action;
    const link = target.closest<HTMLAnchorElement>('a[href]');
    if (opener) {
      e.preventDefault();
      // The window grows out of what was clicked (the icon's tile, not its whole label).
      desktop.open(opener.dataset.open ?? '', opener.dataset.arg, opener.querySelector('.icon-tile') ?? opener);
    } else if (action === 'theme') setTheme('toggle');
    else if (action === 'layout') desktop.toggleLayout();
    else if (action === 'launcher') launcher.toggle();
    else if (action === 'reboot') reboot();
    else if (link && handleLink(link, desktop)) e.preventDefault();
  });
}

function wireKeys(desktop: Desktop, launcher: Launcher): void {
  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      launcher.toggle();
      return;
    }
    const typing = e.target instanceof Element && e.target.closest('input, textarea, select');
    if (e.key === 'Escape' && !typing && !launcher.isOpen() && desktop.wm.activeId) desktop.wm.close(desktop.wm.activeId);
  });
}

function openFromHash(desktop: Desktop): boolean {
  const route = parseHash(location.hash);
  if (!route) return false;
  desktop.open(route.app, route.arg);
  return true;
}

export function bootGinOS(): void {
  const data = readJson<OsData>('os-data');
  const layer = document.getElementById('window-layer');
  const dock = document.getElementById('dock');
  const canvas = document.getElementById('sky') as HTMLCanvasElement | null;
  if (!data || !layer || !dock) {
    // Something is missing: fall back to the plain, scrollable page.
    document.documentElement.classList.remove('js');
    return;
  }

  const sky = canvas ? startSky(canvas) : null;
  const desktop = new Desktop({ data, layer, dock, sky, layoutButton: document.getElementById('menu-layout') });
  const launcher = createLauncher(() => desktop.launcherItems());
  wireEmail(data.email);
  wireClicks(desktop, launcher);
  wireKeys(desktop, launcher);
  window.addEventListener('hashchange', () => openFromHash(desktop));

  const clock = document.getElementById('menu-clock');
  if (clock) startClock(clock);
  const birdLabel = document.getElementById('menu-birds');
  if (birdLabel) {
    const show = () => (birdLabel.textContent = sky ? (sky.isOn() ? String(sky.runner.count) : 'off') : '–');
    show();
    setInterval(show, BIRD_LABEL_MS);
  }

  // On a phone the home screen comes first; on a desktop, start with About open.
  if (!openFromHash(desktop) && !isSmallScreen()) desktop.open('about');
  const screen = document.getElementById('boot');
  const log = document.getElementById('boot-log');
  if (screen && log) void runBoot(screen, log, bootLines(data, sky));
}
