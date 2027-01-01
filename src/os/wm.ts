// Window manager: opens, arranges, focuses, hides and closes windows.
// Three layouts (lib/wm/mode.ts): "single" (one window at a time; opening another
// replaces it), "tile" (windows sit side by side and make room for each other)
// and "float" (free windows you drag and resize). Phones get full-screen sheets.
import { containsPoint, type Rect } from '../lib/wm/geometry';
import { DEFAULT_LAYOUT, showsOneWindow, type LayoutMode } from '../lib/wm/mode';
import { keptInView, swapped, withOpened, without } from '../lib/wm/order';
import { placeFloating } from '../lib/wm/place';
import { DEFAULT_TILE, stackCapacity, tileLayout } from '../lib/wm/tile';
import { returnTarget, withOpener, withoutWindow, type Openers } from '../lib/wm/trail';
import { isSmallScreen } from './dom';
import { trackDrag, type DragHandlers } from './wm-drag';
import { boxOf, DOCK_SPACE, dragFloating, EDGE, pullWithinReach, px, resizeFloating, zoomedRect } from './wm-float';
import { buildFrame, windowIdOf, type Frame, type WindowSpec } from './wm-frame';
import { growFrom, settle, shrinkTo } from './wm-motion';

export type { LayoutMode } from '../lib/wm/mode';
export type { WindowSpec } from './wm-frame';

export interface WindowInfo {
  readonly id: string;
  readonly app: string;
  readonly title: string;
  readonly active: boolean;
  /** Put away in the dock, by the visitor or because there was no room. */
  readonly minimized: boolean;
}

export interface WmHooks {
  /** Called after anything the dock or the address bar should reflect. */
  readonly onChange: () => void;
  /** Where a window goes when put away (its dock chip), for the shrink animation. */
  readonly anchorOf?: (id: string) => DOMRect | null;
  /** Width to keep clear on the left of the desktop (the icons), in px. */
  readonly reservedLeft?: () => number;
  /** Keyboard focus was in window `id`, which is gone or put away, and no window is left to take it. */
  readonly focusAway?: (id: string) => void;
}

interface Entry {
  readonly spec: WindowSpec;
  readonly frame: Frame;
  /** 'min': put away by the visitor, or replaced by another window. 'tucked': no room for it right now. */
  hidden: 'min' | 'tucked' | null;
  /** Geometry to return to after a floating window is zoomed. */
  restore: Rect | null;
}

const MARGIN = 14; // around the tiled area; wider than a window's drop shadow
const ICONS_W = 124; // fallback width of the icon column

export class WindowManager {
  private readonly windows = new Map<string, Entry>();
  /** Tiling order of the windows that want to be on screen: main first. */
  private order: readonly string[] = [];
  /** A tiled window zoomed to fill the whole area, if any. */
  private solo: string | null = null;
  /** Which window each one was opened from: where closing it leads back to. */
  private openers: Openers = new Map();
  private z = 10;
  private active: string | null = null;
  private resizeQueued = false;

  constructor(
    private readonly layer: HTMLElement,
    private readonly hooks: WmHooks,
    private mode: LayoutMode = DEFAULT_LAYOUT,
  ) {
    this.layer.dataset.layout = this.layoutName();
    window.addEventListener('resize', () => this.onResize());
  }

  get activeId(): string | null {
    return this.active;
  }

  get layout(): LayoutMode {
    return this.mode;
  }

  list(): WindowInfo[] {
    return [...this.windows.values()].map((w) => ({
      id: w.spec.id,
      app: w.spec.app,
      title: w.spec.title,
      active: w.spec.id === this.active,
      minimized: w.hidden !== null,
    }));
  }

  /** Open a window, growing it out of `from` (the icon or link that was clicked) if given. */
  open(spec: WindowSpec, from: Element | null = null): void {
    // Measure before anything moves: `from` may sit in a window that is about to be put away.
    const origin = from?.getBoundingClientRect() ?? null;
    const opener = windowIdOf(from);
    this.openers = withOpener(this.openers, spec.id, opener !== null && this.windows.has(opener) ? opener : null);
    if (this.windows.has(spec.id)) {
      this.show(spec.id);
      return;
    }
    const entry: Entry = { spec, frame: buildFrame(spec), hidden: null, restore: null };
    this.wire(entry);
    this.windows.set(spec.id, entry);
    this.bring(spec.id);
    if (!this.tiling()) this.setRect(entry, placeFloating(this.visibleBoxes(), spec, this.area()));
    this.arrange();
    this.layer.append(entry.frame.el);
    this.activate(spec.id);
    this.giveKeyboard(entry);
    void growFrom(entry.frame.el, origin);
    this.hooks.onChange();
  }

  /** Bring an open window up: out of the dock if it was put away, to a good spot, in focus. */
  show(id: string): void {
    const entry = this.windows.get(id);
    if (!entry) return;
    this.bring(id);
    this.arrange();
    this.activate(id);
    this.giveKeyboard(entry);
    this.hooks.onChange();
  }

  /** Make a window the active one without moving anything. */
  focus(id: string): void {
    if (!this.windows.has(id)) return;
    this.activate(id);
    this.hooks.onChange();
  }

  minimize(id: string): void {
    const entry = this.windows.get(id);
    if (!entry || entry.hidden === 'min') return;
    this.order = without(this.order, id, this.isReader);
    if (this.solo === id) this.solo = null;
    if (entry.hidden) entry.hidden = 'min';
    else this.tuck(entry, 'min');
    this.arrange();
    this.focusTopmost();
    this.handFocusOn(entry);
  }

  /** What clicking a dock chip does: bring a hidden window back, focus a visible one, or put the active one away. */
  toggle(id: string): void {
    const entry = this.windows.get(id);
    if (!entry) return;
    if (entry.hidden) this.show(id);
    else if (this.active === id) this.minimize(id);
    else {
      // Already on screen: focus it where it is, so an arrangement made by dragging stays put.
      this.focus(id);
      this.giveKeyboard(entry);
    }
  }

  close(id: string): void {
    const entry = this.windows.get(id);
    if (!entry) return;
    // One window at a time: closing the one on show leads back to the window it was opened from.
    const back = showsOneWindow(this.mode) && !entry.hidden ? returnTarget(this.openers, id, (other) => this.windows.has(other)) : null;
    this.windows.delete(id);
    this.openers = withoutWindow(this.openers, id);
    this.order = without(this.order, id, this.isReader);
    if (this.solo === id) this.solo = null;
    this.dismiss(entry);
    if (back) {
      this.show(back);
      return;
    }
    this.arrange();
    this.focusTopmost();
    this.handFocusOn(entry);
  }

  /** Zoom: a tiled window takes the whole area; a floating one fills the desktop. Again to undo. */
  toggleZoom(id: string): void {
    const entry = this.windows.get(id);
    if (!entry || isSmallScreen()) return;
    if (this.tiling()) this.solo = this.solo === id ? null : id;
    else this.zoomFloating(entry);
    this.arrange();
    this.activate(id);
    this.hooks.onChange();
    this.handFocusOn();
  }

  setLayout(mode: LayoutMode): void {
    this.mode = mode;
    this.solo = null;
    for (const entry of this.windows.values()) entry.restore = null;
    if (showsOneWindow(mode)) this.putAwayAllBut(this.active ?? this.order[0] ?? null);
    this.arrange();
    this.keepActive();
    this.handFocusOn();
  }

  private readonly isReader = (id: string): boolean => this.windows.get(id)?.spec.grow ?? false;

  /** Whether the manager decides where windows go (single and tile), not the visitor or the phone's CSS. */
  private tiling(): boolean {
    return this.mode !== 'float' && !isSmallScreen();
  }

  /** What the stylesheet sees: the layout, or 'float' wherever windows are not placed for the visitor. */
  private layoutName(): LayoutMode {
    return this.tiling() ? this.mode : 'float';
  }

  /** The part of the desktop windows may use: clear of the icons and the dock. */
  private area(): Rect {
    const left = Math.max(EDGE, Math.round(this.hooks.reservedLeft?.() ?? ICONS_W));
    return { left, top: MARGIN, width: this.layer.clientWidth - left - MARGIN, height: this.layer.clientHeight - MARGIN - DOCK_SPACE };
  }

  private visibleBoxes(): Rect[] {
    return [...this.windows.values()].filter((w) => !w.hidden && w.frame.el.isConnected).map((w) => boxOf(w.frame.el));
  }

  /** How many windows the tiled area shows at once. */
  private room(): number {
    return showsOneWindow(this.mode) ? 1 : 1 + stackCapacity(this.area());
  }

  /** Put `id` where an asked-for window belongs in the order, and never where it would not show. */
  private bring(id: string): void {
    if (showsOneWindow(this.mode)) this.putAwayAllBut(id);
    else {
      const next = withOpened(this.order, id, this.isReader);
      this.order = this.tiling() ? keptInView(next, id, this.room()) : next;
    }
    if (this.solo !== id) this.solo = null;
  }

  /** One window at a time: `id` has the desktop to itself and every other window waits in the dock. */
  private putAwayAllBut(id: string | null): void {
    for (const [other, entry] of this.windows) {
      if (other === id) continue;
      if (entry.hidden) entry.hidden = 'min';
      else this.tuck(entry, 'min');
    }
    this.order = id !== null && this.windows.has(id) ? [id] : [];
  }

  private tiles(): ReadonlyMap<string, Rect> {
    const wanted = this.order.flatMap((id) => {
      const spec = this.windows.get(id)?.spec;
      return spec ? [{ id, width: spec.width, height: spec.height, grow: spec.grow }] : [];
    });
    return tileLayout(wanted, this.area(), { ...DEFAULT_TILE, solo: this.solo }).rects;
  }

  /** Give every window that wants to be on screen its place; put away the ones that do not fit. */
  private arrange(): void {
    // The window in use is never the one that gets put away for lack of room.
    if (this.tiling() && this.active) this.order = keptInView(this.order, this.active, this.room());
    const tiles = this.tiling() ? this.tiles() : null;
    this.layer.dataset.layout = this.layoutName();
    for (const id of this.order) {
      const entry = this.windows.get(id);
      if (!entry) continue;
      const rect = tiles?.get(id);
      if (tiles && !rect) {
        if (!entry.hidden) this.tuck(entry, 'tucked');
        continue;
      }
      if (entry.hidden) this.reveal(entry, rect);
      else if (rect) this.setRect(entry, rect);
      entry.frame.el.classList.toggle('is-max', tiles ? this.solo === id : entry.restore !== null);
    }
  }

  private setRect({ frame }: Entry, rect: Rect): void {
    Object.assign(frame.el.style, { left: px(rect.left), top: px(rect.top), width: px(rect.width), height: px(rect.height) });
  }

  private activate(id: string | null): void {
    this.active = id;
    for (const [key, entry] of this.windows) entry.frame.el.classList.toggle('is-active', key === id);
    const entry = id ? this.windows.get(id) : undefined;
    if (entry) entry.frame.el.style.zIndex = String(++this.z);
  }

  /** After re-arranging: if the active window was put away, hand focus to another. */
  private keepActive(): void {
    const current = this.active ? this.windows.get(this.active) : undefined;
    if (current && !current.hidden) this.hooks.onChange();
    else this.focusTopmost();
  }

  /**
   * If keyboard focus is stranded in a window that is gone or put away (`left`, or any
   * hidden one), move it to the active window, or out of the windows altogether.
   */
  private handFocusOn(left?: Entry): void {
    const focused = document.activeElement;
    const holder = left ?? [...this.windows.values()].find((w) => w.hidden && w.frame.el.contains(focused));
    if (!holder || !(holder.frame.el.contains(focused) || focused === document.body)) return;
    const next = this.active ? this.windows.get(this.active) : undefined;
    if (next) this.giveKeyboard(next);
    else this.hooks.focusAway?.(holder.spec.id);
  }

  /** Hand the keyboard to a window: to the element it names (the terminal's prompt), else to its frame. */
  private giveKeyboard({ spec, frame }: Entry): void {
    (spec.focus?.() ?? frame.el).focus({ preventScroll: true });
  }

  private focusTopmost(): void {
    const visible = [...this.windows.values()].filter((w) => !w.hidden);
    const top = visible.sort((a, b) => Number(b.frame.el.style.zIndex) - Number(a.frame.el.style.zIndex))[0];
    this.activate(top?.spec.id ?? null);
    this.hooks.onChange();
  }

  /** Shrink a window into its dock chip and hide it. */
  private tuck(entry: Entry, kind: 'min' | 'tucked'): void {
    const { el } = entry.frame;
    entry.hidden = kind;
    if (this.active === entry.spec.id) this.active = null;
    el.classList.remove('is-active');
    el.classList.add('is-leaving');
    void shrinkTo(el, this.hooks.anchorOf?.(entry.spec.id) ?? null).then(() => {
      if (!entry.hidden) return; // brought back while it was shrinking
      el.classList.add('is-min');
      settle(el);
    });
  }

  /** Bring a hidden window back, growing out of its dock chip (straight into `rect` when tiled). */
  private reveal(entry: Entry, rect?: Rect): void {
    const { el } = entry.frame;
    entry.hidden = null;
    settle(el);
    if (rect) {
      // It was away while the others moved: jump to the new spot, do not slide there.
      el.classList.add('no-anim');
      this.setRect(entry, rect);
      void el.offsetWidth;
      el.classList.remove('no-anim');
    }
    el.classList.remove('is-min', 'is-leaving');
    void growFrom(el, this.hooks.anchorOf?.(entry.spec.id) ?? null);
  }

  /** Fade a closed window out, then return its content to the page and remove it. */
  private dismiss({ frame, spec }: Entry): void {
    const { el } = frame;
    el.classList.add('is-leaving');
    void shrinkTo(el, null).then(() => {
      // Only send the content home if it was not already re-opened in a new window.
      if (spec.home && el.contains(spec.content)) spec.home.append(spec.content);
      el.remove();
    });
  }

  private zoomFloating(entry: Entry): void {
    if (entry.restore) {
      this.setRect(entry, entry.restore);
      entry.restore = null;
      return;
    }
    entry.restore = boxOf(entry.frame.el);
    this.setRect(entry, zoomedRect(this.layer));
  }

  private wire(entry: Entry): void {
    const { id } = entry.spec;
    const { el, bar, grip, close, min, max } = entry.frame;
    // Clicking or tabbing into a window makes it the active one.
    const activate = () => this.active !== id && this.focus(id);
    el.addEventListener('pointerdown', activate);
    el.addEventListener('focusin', activate);
    close.addEventListener('click', () => this.close(id));
    min.addEventListener('click', () => this.minimize(id));
    max.addEventListener('click', () => this.toggleZoom(id));
    bar.addEventListener('dblclick', (e) => !(e.target as HTMLElement).closest('.win-btn') && this.toggleZoom(id));
    const usable = (down: PointerEvent) => !(down.target as HTMLElement).closest('.win-btn') && !isSmallScreen();
    trackDrag(bar, (down) => (!usable(down) ? null : this.tiling() ? this.dragTile(entry) : dragFloating(el, this.layer)));
    trackDrag(grip, (down) => (usable(down) && !this.tiling() ? resizeFloating(el, this.layer) : null));
  }

  /** Tiled: carry the window around; dropping it on another one swaps their places. */
  private dragTile(entry: Entry): DragHandlers | null {
    if (this.solo) return null;
    const { el } = entry.frame;
    let target: string | null = null;
    return {
      start: () => el.classList.add('is-dragging'),
      move: (dx, dy, event) => {
        el.style.translate = `${dx}px ${dy}px`;
        target = this.tileUnder(event, entry.spec.id);
        for (const [id, other] of this.windows) other.frame.el.classList.toggle('is-drop-target', id === target);
      },
      end: (cancelled) => {
        el.classList.remove('is-dragging');
        el.style.translate = '';
        for (const other of this.windows.values()) other.frame.el.classList.remove('is-drop-target');
        if (!target || cancelled) return;
        this.order = swapped(this.order, entry.spec.id, target);
        this.arrange();
        this.hooks.onChange();
      },
    };
  }

  private tileUnder(event: PointerEvent, except: string): string | null {
    const origin = this.layer.getBoundingClientRect();
    const x = event.clientX - origin.left;
    const y = event.clientY - origin.top;
    for (const [id, entry] of this.windows) {
      if (id !== except && !entry.hidden && containsPoint(boxOf(entry.frame.el), x, y)) return id;
    }
    return null;
  }

  /** The browser window changed size: re-tile, or pull stray floating windows back within reach. */
  private onResize(): void {
    if (this.resizeQueued) return;
    this.resizeQueued = true;
    requestAnimationFrame(() => {
      this.resizeQueued = false;
      const before = this.hiddenIds();
      this.arrange();
      // On a phone CSS pins every window full-screen; their floating positions must survive that.
      if (!this.tiling() && !isSmallScreen()) this.keepReachable();
      // Only tell the dock when a window came or went; a resize fires many times a second.
      if (this.hiddenIds() !== before) this.keepActive();
      this.handFocusOn();
    });
  }

  private hiddenIds(): string {
    return [...this.windows.values()].filter((w) => w.hidden).map((w) => w.spec.id).join('|');
  }

  /** Floating windows: a zoomed one keeps filling the desktop, the others stay within reach. */
  private keepReachable(): void {
    for (const entry of this.windows.values()) {
      if (entry.restore) this.setRect(entry, zoomedRect(this.layer));
      else pullWithinReach(entry.frame.el, this.layer);
    }
  }
}
