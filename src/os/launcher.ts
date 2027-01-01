// ⌘K launcher: type to find any app, paper, post or project.
import { filterItems, type Searchable } from '../lib/search';
import { h } from './dom';

export interface LauncherItem extends Searchable {
  readonly run: () => void;
}

export interface Launcher {
  toggle(): void;
  close(): void;
  isOpen(): boolean;
}

const OPTION_ID = 'launcher-option-';

function buildRow(item: LauncherItem, index: number, selected: boolean): HTMLElement {
  return h('li', { class: 'launcher-item', role: 'option', id: `${OPTION_ID}${index}`, 'aria-selected': String(selected) }, [
    h('span', { class: 'launcher-kind' }, [item.kind]),
    h('span', { class: 'launcher-label' }, [item.label]),
  ]);
}

export function createLauncher(getItems: () => LauncherItem[]): Launcher {
  const input = h('input', {
    class: 'launcher-input', type: 'text', role: 'combobox', placeholder: 'search apps, papers, posts, projects…',
    'aria-label': 'Search', 'aria-expanded': 'true', 'aria-controls': 'launcher-list', autocomplete: 'off', spellcheck: 'false',
  });
  const list = h('ul', { class: 'launcher-list', role: 'listbox', id: 'launcher-list' });
  const overlay = h('div', { class: 'launcher', hidden: '' }, [h('div', { class: 'launcher-box', role: 'dialog', 'aria-label': 'Search' }, [input, list])]);
  document.body.append(overlay);

  let results: LauncherItem[] = [];
  let selected = 0;
  let opener: HTMLElement | null = null; // what had focus before the launcher opened

  const close = () => {
    if (overlay.hidden) return;
    overlay.hidden = true;
    opener?.focus({ preventScroll: true });
  };
  const choose = (item: LauncherItem | undefined) => {
    if (!item) return;
    overlay.hidden = true; // the chosen item decides where focus goes next
    item.run();
  };
  const render = () => {
    results = filterItems(getItems(), input.value);
    selected = Math.min(selected, Math.max(0, results.length - 1));
    const rows = results.map((item, i) => {
      const row = buildRow(item, i, i === selected);
      row.addEventListener('click', () => choose(item));
      return row;
    });
    list.replaceChildren(...(rows.length ? rows : [h('li', { class: 'launcher-empty' }, ['nothing matches.'])]));
    if (rows.length) input.setAttribute('aria-activedescendant', `${OPTION_ID}${selected}`);
    else input.removeAttribute('aria-activedescendant');
    rows[selected]?.scrollIntoView({ block: 'nearest' });
  };

  input.addEventListener('input', () => {
    selected = 0;
    render();
  });
  // Keys are handled on the whole overlay, so they work wherever focus is inside it.
  overlay.addEventListener('keydown', (e) => {
    if (e.isComposing) return; // let an input method finish its own Enter
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const step = e.key === 'ArrowDown' ? 1 : -1;
      selected = (selected + step + results.length) % Math.max(1, results.length);
      render();
    } else if (e.key === 'Enter') {
      choose(results[selected]);
    } else if (e.key === 'Escape') {
      e.stopPropagation();
      close();
    } else if (e.key === 'Tab') {
      e.preventDefault(); // focus stays in the launcher while it is open
      input.focus();
    }
  });
  overlay.addEventListener('pointerdown', (e) => e.target === overlay && close());

  return {
    close,
    isOpen: () => !overlay.hidden,
    toggle() {
      if (!overlay.hidden) {
        close();
        return;
      }
      opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      overlay.hidden = false;
      input.value = '';
      selected = 0;
      render();
      input.focus();
    },
  };
}
