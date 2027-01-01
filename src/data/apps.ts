// The apps of GinOS: one entry per window. Colours live in styles/tokens.css (--c-<id>).

export interface AppDef {
  readonly id: string;
  /** Label under the desktop icon and in the menu bar. */
  readonly label: string;
  /** Window title. */
  readonly title: string;
  /** One-liner shown in the terminal's `help`. */
  readonly desc: string;
  readonly width: number;
  readonly height: number;
  /** A window to read or work in: it takes the main spot and may grow. Small utilities keep their size. */
  readonly reader: boolean;
  /** Shown in the top menu bar. */
  readonly menu: boolean;
  /** Has an icon on the desktop. */
  readonly desk: boolean;
  /** SVG path markup for a 34×34 line icon. */
  readonly icon: string;
}

export const apps: readonly AppDef[] = [
  {
    id: 'about', label: 'About', title: 'About — about.md', desc: 'who I am', width: 620, height: 600, reader: true, menu: true, desk: true,
    icon: '<circle cx="17" cy="12" r="5"/><path d="M7 28c0-5.5 4.5-9 10-9s10 3.5 10 9"/>',
  },
  {
    id: 'papers', label: 'Papers', title: 'Papers — ~/papers', desc: 'publications', width: 700, height: 620, reader: true, menu: true, desk: true,
    icon: '<rect x="8" y="5" width="18" height="24" rx="1.5"/><line x1="12" y1="12" x2="22" y2="12"/><line x1="12" y1="17" x2="22" y2="17"/><line x1="12" y1="22" x2="19" y2="22"/>',
  },
  {
    id: 'projects', label: 'Projects', title: 'Projects — ~/projects', desc: 'things I build', width: 680, height: 560, reader: true, menu: true, desk: true,
    icon: '<path d="M17 5l10 5.5v11L17 27 7 21.5v-11L17 5z"/><path d="M7 10.5L17 16l10-5.5"/><line x1="17" y1="16" x2="17" y2="27"/>',
  },
  {
    id: 'blog', label: 'Blog', title: 'papyrus — ~/blog', desc: 'writing', width: 540, height: 400, reader: false, menu: true, desk: true,
    icon: '<path d="M8 26l1.5-5L22 8.5l3.5 3.5L13 24.5 8 26z"/><line x1="20" y1="10.5" x2="23.5" y2="14"/>',
  },
  {
    id: 'contact', label: 'Contact', title: 'Contact — contact.txt', desc: 'get in touch', width: 460, height: 330, reader: false, menu: true, desk: true,
    icon: '<rect x="6" y="9" width="22" height="16" rx="1.5"/><path d="M6 11l11 8 11-8"/>',
  },
  {
    id: 'terminal', label: 'Terminal', title: 'Terminal — gsh', desc: 'the shell (you are here)', width: 640, height: 420, reader: true, menu: false, desk: true,
    icon: '<rect x="5" y="7" width="24" height="20" rx="1.5"/><path d="M10 15l4 3-4 3"/><line x1="17" y1="22" x2="23" y2="22"/>',
  },
  {
    id: 'flock', label: 'Murmuration', title: 'Murmuration', desc: 'the starlings', width: 400, height: 600, reader: false, menu: false, desk: true,
    icon: '<path d="M4 13c2.2-3.4 4.4-3.4 6.5 0 2.1-3.4 4.3-3.4 6.5 0"/><path d="M16 21c2.2-3.4 4.4-3.4 6.5 0 2.1-3.4 4.3-3.4 6.5 0"/><path d="M9 26c1.6-2.4 3.2-2.4 4.7 0 1.5-2.4 3.1-2.4 4.7 0"/><path d="M20 10c1.4-2.1 2.8-2.1 4.1 0 1.3-2.1 2.7-2.1 4.1 0"/>',
  },
  {
    id: 'system', label: 'About GinOS', title: 'About GinOS', desc: 'about this machine', width: 440, height: 470, reader: false, menu: false, desk: false,
    icon: '<circle cx="17" cy="17" r="11"/><line x1="17" y1="15.5" x2="17" y2="23"/><circle cx="17" cy="11" r="0.6"/>',
  },
];

export const OS_VERSION = '3.0';
