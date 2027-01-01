// A short boot log, once per browser session. Click or press a key to skip.
import { h } from './dom';

const KEY = 'ginos-booted';
const LINE_MS = 130;
const FADE_MS = 260;

function alreadyBooted(): boolean {
  try {
    return sessionStorage.getItem(KEY) === '1';
  } catch {
    return true; // no storage: never show it rather than show it every time
  }
}

function remember(booted: boolean): void {
  try {
    if (booted) sessionStorage.setItem(KEY, '1');
    else sessionStorage.removeItem(KEY);
  } catch {
    /* nothing to remember with */
  }
}

/** Show the boot log (unless seen this session or motion is reduced); resolves when it is gone. */
export function runBoot(screen: HTMLElement, log: HTMLElement, lines: readonly string[]): Promise<void> {
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (alreadyBooted() || reduced) return Promise.resolve();
  remember(true);
  screen.classList.add('is-on');

  return new Promise((resolve) => {
    let index = 0;
    const finish = () => {
      clearInterval(timer);
      window.removeEventListener('keydown', onKey, true);
      screen.removeEventListener('click', finish);
      screen.classList.add('is-off');
      setTimeout(() => screen.classList.remove('is-on', 'is-off'), FADE_MS);
      resolve();
    };
    const timer = setInterval(() => {
      if (index >= lines.length) {
        finish();
        return;
      }
      const line = lines[index++];
      const ok = line.startsWith('[ ok ]');
      log.append(...(ok ? ['[ ', h('span', { class: 'ok' }, ['ok']), ` ]${line.slice(6)}\n`] : [`${line}\n`]));
    }, LINE_MS);
    // The key that skips the boot log must not also reach the desktop (Escape
    // would close the window waiting underneath), so catch it first.
    const onKey = (e: KeyboardEvent) => {
      e.stopPropagation();
      finish();
    };
    window.addEventListener('keydown', onKey, true);
    screen.addEventListener('click', finish);
  });
}

export function reboot(): void {
  remember(false);
  location.assign(location.pathname);
}
