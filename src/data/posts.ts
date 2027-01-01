// Blog posts from src/content/blog, newest first, with the same URLs as the old site.
import { getCollection, type CollectionEntry } from 'astro:content';

export interface Post {
  readonly entry: CollectionEntry<'blog'>;
  readonly slug: string;
  /** /blog/<year>/<slug>/ — identical to the old al-folio permalinks. */
  readonly url: string;
  readonly dateText: string;
  readonly isoDate: string;
}

const DATE_FORMAT = new Intl.DateTimeFormat('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });

export async function getPosts(): Promise<Post[]> {
  const entries = await getCollection('blog', ({ data }) => !data.draft);
  return entries
    .sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf())
    .map((entry) => ({
      entry,
      slug: entry.id,
      url: `/blog/${entry.data.date.getUTCFullYear()}/${entry.id}/`,
      dateText: DATE_FORMAT.format(entry.data.date),
      isoDate: entry.data.date.toISOString().slice(0, 10),
    }));
}

export interface TocItem {
  readonly depth: number;
  readonly slug: string;
  readonly text: string;
}

/**
 * Table of contents for a post. Slugs come from the renderer; labels are read
 * from the markdown source so headings containing math stay readable.
 */
export function buildToc(body: string, headings: ReadonlyArray<{ depth: number; slug: string; text: string }>): TocItem[] {
  const labels = body
    .replace(/```[\s\S]*?```/g, '')
    .split('\n')
    .filter((line) => /^#{1,6}\s/.test(line))
    .map((line) => line.replace(/^#+\s+/, '').replace(/\$/g, '').replace(/[*_`]/g, '').trim());
  return headings
    .map((h, i) => ({ depth: h.depth, slug: h.slug, text: labels.length === headings.length ? labels[i] : h.text }))
    .filter((h) => h.depth === 2 || h.depth === 3);
}
