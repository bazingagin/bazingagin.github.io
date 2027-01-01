// Filtering for the ⌘K launcher: every word of the query must appear somewhere.

export interface Searchable {
  readonly kind: string;
  readonly label: string;
  readonly keywords?: string;
}

export function filterItems<T extends Searchable>(items: readonly T[], query: string, limit = 40): T[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return items.slice(0, limit);
  return items
    .filter((item) => {
      const haystack = `${item.kind} ${item.label} ${item.keywords ?? ''}`.toLowerCase();
      return words.every((word) => haystack.includes(word));
    })
    .slice(0, limit);
}
