// A post's contents list, as sections with their sub-sections under them.

export interface TocEntry {
  /** Heading level: 2 for a section, 3 for a sub-section. */
  readonly depth: number;
  /** The heading's address on the page (without the #). */
  readonly slug: string;
  readonly text: string;
}

export interface TocGroup {
  readonly slug: string;
  readonly text: string;
  readonly parts: readonly TocEntry[];
}

/** The heading level that starts a group. */
const SECTION_DEPTH = 2;

/**
 * Groups a flat list of headings: each section with the sub-sections that follow it.
 * A sub-section that comes before any section has nothing to go under, so it stands
 * on its own.
 */
export function groupToc(items: readonly TocEntry[]): TocGroup[] {
  return items.reduce<TocGroup[]>((groups, item) => {
    const last = groups.at(-1);
    if (item.depth === SECTION_DEPTH || last === undefined) return [...groups, { slug: item.slug, text: item.text, parts: [] }];
    return [...groups.slice(0, -1), { ...last, parts: [...last.parts, item] }];
  }, []);
}
