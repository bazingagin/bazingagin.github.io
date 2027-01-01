import { store } from './dom';

export type Theme = 'light' | 'dark';
const KEY = 'ginos-theme';
export const THEME_EVENT = 'ginos:theme';

export function currentTheme(): Theme {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}

/** Switch theme, remember it, and tell anything that paints its own colours. */
export function setTheme(value: Theme | 'toggle'): Theme {
  const next: Theme = value === 'toggle' ? (currentTheme() === 'dark' ? 'light' : 'dark') : value;
  document.documentElement.dataset.theme = next;
  store.set(KEY, next);
  document.dispatchEvent(new CustomEvent(THEME_EVENT, { detail: next }));
  return next;
}
