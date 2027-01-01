// Papers window: filter (all / selected), search box, abstract + BibTeX toggles, copy.
import { scrollWithin } from '../dom';

const FLASH_MS = 1600;

function applyFilter(root: HTMLElement, selectedOnly: boolean, query: string): void {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  let shown = 0;
  root.querySelectorAll<HTMLElement>('.year-group').forEach((group) => {
    let inGroup = 0;
    group.querySelectorAll<HTMLElement>('.paper').forEach((paper) => {
      const text = paper.dataset.text ?? '';
      const visible = (!selectedOnly || paper.dataset.selected === 'true') && words.every((w) => text.includes(w));
      paper.hidden = !visible;
      if (visible) inGroup++;
    });
    group.hidden = inGroup === 0;
    shown += inGroup;
  });
  const empty = root.querySelector<HTMLElement>('[data-empty]');
  if (empty) empty.hidden = shown > 0;
}

function currentFilter(root: HTMLElement): { selectedOnly: boolean; query: string } {
  return {
    selectedOnly: root.querySelector('[data-filter="selected"]')?.getAttribute('aria-pressed') === 'true',
    query: root.querySelector<HTMLInputElement>('[data-paper-search]')?.value ?? '',
  };
}

function setFilter(root: HTMLElement, selectedOnly: boolean, query?: string): void {
  root.querySelectorAll<HTMLElement>('[data-filter]').forEach((button) => {
    button.setAttribute('aria-pressed', String((button.dataset.filter === 'selected') === selectedOnly));
  });
  const search = root.querySelector<HTMLInputElement>('[data-paper-search]');
  if (search && query !== undefined) search.value = query;
  applyFilter(root, selectedOnly, search?.value ?? '');
}

function togglePanel(root: HTMLElement, button: HTMLElement, force?: boolean): void {
  const panel = root.querySelector<HTMLElement>(`#${CSS.escape(button.dataset.toggle ?? '')}`);
  if (!panel) return;
  const open = panel.classList.toggle('is-open', force);
  button.setAttribute('aria-expanded', String(open));
}

async function copyPanel(root: HTMLElement, button: HTMLElement): Promise<void> {
  const text = root.querySelector(`#${CSS.escape(button.dataset.copy ?? '')} pre`)?.textContent ?? '';
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = 'copied';
  } catch {
    button.textContent = 'select and copy by hand';
  }
  setTimeout(() => (button.textContent = 'copy'), 1500);
}

export function initPapers(root: HTMLElement): void {
  root.addEventListener('click', (e) => {
    const target = (e.target as HTMLElement).closest<HTMLElement>('[data-filter], [data-toggle], [data-copy]');
    if (!target) return;
    if (target.dataset.filter) setFilter(root, target.dataset.filter === 'selected');
    else if (target.dataset.toggle) togglePanel(root, target);
    else void copyPanel(root, target);
  });
  root.querySelector('[data-paper-search]')?.addEventListener('input', () => {
    const { selectedOnly, query } = currentFilter(root);
    applyFilter(root, selectedOnly, query);
  });
}

/** Show the list as asked: "selected", a paper key to jump to, or everything. */
export function showPapers(root: HTMLElement, arg?: string): void {
  if (!arg) return;
  if (arg === 'selected' || arg === 'all') {
    setFilter(root, arg === 'selected', '');
    return;
  }
  const paper = root.querySelector<HTMLElement>(`#${CSS.escape(`paper-${arg}`)}`);
  if (!paper) return;
  setFilter(root, false, '');
  const abstractButton = paper.querySelector<HTMLElement>('[data-toggle^="abs-"]');
  if (abstractButton) togglePanel(root, abstractButton, true);
  scrollWithin(paper, 72); // leave room for the sticky toolbar
  paper.classList.add('is-flash');
  setTimeout(() => paper.classList.remove('is-flash'), FLASH_MS);
}

/** Scroll a project card into view and highlight it briefly. */
export function showProject(root: HTMLElement, id?: string): void {
  const card = id ? root.querySelector<HTMLElement>(`#${CSS.escape(`project-${id}`)}`) : null;
  if (!card) return;
  scrollWithin(card);
  card.classList.add('is-flash');
  setTimeout(() => card.classList.remove('is-flash'), FLASH_MS);
}
