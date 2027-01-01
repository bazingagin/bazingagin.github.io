// Lay the site's content out as a home directory for the terminal.
import { dir, file, type VDir } from './vfs';

export interface SiteFsData {
  readonly about: string;
  readonly contact: string;
  readonly papers: ReadonlyArray<{ key: string; bibtex: string }>;
  readonly projects: ReadonlyArray<{ id: string; text: string }>;
  readonly posts: ReadonlyArray<{ slug: string; text: string }>;
}

export function buildSiteFs(data: SiteFsData): VDir {
  const home = dir('gin', [
    file('about.md', data.about, { app: 'about' }),
    file('contact.txt', data.contact, { app: 'contact' }),
    dir(
      'papers',
      data.papers.map((p) => file(`${p.key}.bib`, p.bibtex, { app: 'papers', arg: p.key })),
      { app: 'papers' },
    ),
    dir(
      'projects',
      data.projects.map((p) => file(`${p.id}.md`, p.text, { app: 'projects', arg: p.id })),
      { app: 'projects' },
    ),
    dir(
      'blog',
      data.posts.map((p) => file(`${p.slug}.md`, p.text, { app: 'post', arg: p.slug })),
      { app: 'blog' },
    ),
  ]);
  return dir('', [dir('home', [home])]);
}
