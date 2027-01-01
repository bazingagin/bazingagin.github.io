// The dock lists open windows; click a chip to bring a window up or tuck it away.
import { h } from './dom';
import type { WindowManager } from './wm';

export function renderDock(dock: HTMLElement, wm: WindowManager): void {
  // The chips are rebuilt on every change; remember which one had keyboard focus.
  const focused = dock.contains(document.activeElement) ? (document.activeElement as HTMLElement).dataset.winId : undefined;
  const chips = wm.list().map((info) => {
    const shortTitle = info.title.split(' — ')[0];
    const chip = h('button', { class: `dock-chip${info.active ? ' is-active' : ''}${info.minimized ? ' is-min' : ''}`, type: 'button', 'data-app': info.app, 'data-win-id': info.id, title: info.title }, [
      h('span', {}, [shortTitle]),
    ]);
    chip.addEventListener('click', () => wm.toggle(info.id));
    return chip;
  });
  dock.replaceChildren(...chips);
  if (focused) chips.find((chip) => chip.dataset.winId === focused)?.focus();
}
